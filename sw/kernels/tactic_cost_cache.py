"""CA-measured cycle calibration cache for 3.1 Tier-2 TacticPool strategies.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §1.3, §3.4
Contracts: arch/configs/npu_sku_params.jsonc

Measured `ca_model` cycles strictly override analytical primitive estimates when available,
preventing cost-model drift for complex or auto-generated Tier-2 micro-kernels.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class CalibratedTacticCost:
    sku_name: str
    op_kind: str
    tactic_id: str
    shape_key: str
    ca_cycles: int
    est_mfu: float = 0.0
    pct_of_roofline: float = 0.0
    bottleneck: str = "UNKNOWN"


class TacticCostCache:
    """Deterministic key-value cache mapping (sku, op_kind, tactic_id, shape_key) -> CA cycles."""

    def __init__(self, entries: Optional[Dict[Tuple[str, str, str, str], CalibratedTacticCost]] = None) -> None:
        self._entries: Dict[Tuple[str, str, str, str], CalibratedTacticCost] = dict(entries or {})

    @staticmethod
    def make_key(sku_name: str, op_kind: str, tactic_id: str, shape_key: str) -> Tuple[str, str, str, str]:
        return (sku_name, op_kind, tactic_id, shape_key)

    def put(self, record: CalibratedTacticCost) -> None:
        key = self.make_key(record.sku_name, record.op_kind, record.tactic_id, record.shape_key)
        self._entries[key] = record

    def get(self, sku_name: str, op_kind: str, tactic_id: str, shape_key: str) -> Optional[CalibratedTacticCost]:
        return self._entries.get(self.make_key(sku_name, op_kind, tactic_id, shape_key))

    def resolve_cycles(
        self,
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        analytical_cycles: int,
    ) -> Tuple[int, str]:
        """Return (cycles, source) preferring CA-measured cache over analytical estimate."""
        hit = self.get(sku_name, op_kind, tactic_id, shape_key)
        if hit is not None:
            return hit.ca_cycles, "ca_cache"
        return analytical_cycles, "analytical"

    def save(self, path: Path) -> None:
        payload = [asdict(v) for _, v in sorted(self._entries.items())]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TacticCostCache":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        cache = cls()
        for item in raw:
            cache.put(CalibratedTacticCost(**item))
        return cache
