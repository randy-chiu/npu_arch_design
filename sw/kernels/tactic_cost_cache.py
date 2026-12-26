"""TacticCostCache v1.0 — Persistent 7-tuple CA-calibrated tactic cost cache with atomic merge & poison defense.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §2.2, §5.3, §5.4, §5.4.1, §5.4.2, §4.6.3
Contracts: sw/common/shape_key.py, arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Enforces:
- Top-level `schema_version = "1.0"` and 7-tuple composite key
  `(sku_name, sku_sha256, isa_sha256, ca_preset, op_kind, shape_key, tactic_id)`
  with full 64-char hex SHA-256 equality matching.
- Mandatory `canonical_op_kind(op_kind)` normalization at `get()`, `put()`, and
  `upsert_and_save_atomic()` entrypoints.
- Asymmetric safety:
  * Write path (`upsert_and_save_atomic`): refuse to overwrite corrupt, wrong-version,
    or poisoned existing files (preserving original bytes unchanged and raising
    `TacticCostCacheError`); otherwise merge preserving sibling SKU/preset entries and
    commit atomically via same-directory `.tmp` + `flush` + `os.fsync` + `os.replace`.
  * Read path (`load`): graceful fallback to empty cache + `load_warnings` on container
    corruption, per-entry strong-type poison defense (`type(ca_cycles) is int and ca_cycles > 0`,
    `tail_sentinel_0xde_ok is True`, 7-enum `bottleneck_class`), and non-spamming
    `stale_hash_count` accumulation for environment fingerprint mismatches.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

from sw.common.shape_key import (
    canonical_op_kind,
    canonical_shape_key,
    compute_canonical_jsonc_sha256,
)

CACHE_SCHEMA_VERSION: str = "1.0"

VALID_BOTTLENECK_CLASSES: FrozenSet[str] = frozenset(
    {
        "COMPUTE_BOUND",
        "AXI_BW_BOUND",
        "AXI_LATENCY_BOUND",
        "L1_CONFLICT_BOUND",
        "PPU_VEC_BOUND",
        "FRONTEND_ISSUE_BOUND",
        "SYNC_BUBBLE_BOUND",
    }
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SKU_JSONC = _REPO_ROOT / "arch" / "configs" / "npu_sku_params.jsonc"
_DEFAULT_ISA_JSONC = _REPO_ROOT / "arch" / "configs" / "npu_isa_v1.jsonc"

CacheKey7 = Tuple[str, str, str, str, str, str, str]


class TacticCostCacheError(ValueError):
    """Deterministic validation / write-guard error for TacticCostCache v1.0."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@lru_cache(maxsize=4)
def get_default_sku_sha256(path: Optional[str] = None) -> str:
    """Return canonical 64-char hex SHA-256 of arch/configs/npu_sku_params.jsonc."""
    target = Path(path) if path else _DEFAULT_SKU_JSONC
    return compute_canonical_jsonc_sha256(target)


@lru_cache(maxsize=4)
def get_default_isa_sha256(path: Optional[str] = None) -> str:
    """Return canonical 64-char hex SHA-256 of arch/configs/npu_isa_v1.jsonc."""
    target = Path(path) if path else _DEFAULT_ISA_JSONC
    return compute_canonical_jsonc_sha256(target)


def _is_valid_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.match(val))


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_strict_pos_int(val: Any) -> bool:
    """Strictly require exact `int` (reject `bool`, `float`, `<= 0`, `str`, `None`)."""
    return type(val) is int and val > 0


def _is_finite_number(val: Any) -> bool:
    return (not isinstance(val, bool)) and isinstance(val, (int, float)) and math.isfinite(float(val))


def format_cache_disk_key(
    sku_name: str,
    sku_sha256: str,
    isa_sha256: str,
    ca_preset: str,
    op_kind: str,
    shape_key: str,
    tactic_id: str,
) -> str:
    """Format canonical v1.0 disk dictionary key string (p1_kernels_lld.md §5.4.1)."""
    canon_op = canonical_op_kind(op_kind)
    return f"{sku_name}|{sku_sha256[:16]}|{isa_sha256[:16]}|{ca_preset}|{canon_op}|{shape_key}|{tactic_id}"


@dataclass(frozen=True)
class CalibratedTacticCost:
    """Strongly typed CA-calibrated tactic cost entry (TacticCostCache v1.0)."""

    sku_name: str
    op_kind: str
    tactic_id: str
    shape_key: str
    ca_cycles: int
    est_mfu: float = 0.0
    pct_of_roofline: float = 0.0
    bottleneck_class: str = "COMPUTE_BOUND"
    sku_sha256: str = ""
    isa_sha256: str = ""
    ca_preset: str = "asic"
    verified_backends: Tuple[str, ...] = ("pv",)
    tail_sentinel_0xde_ok: bool = True
    source_plugin: str = "builtin"
    timestamp_utc: str = ""
    bottleneck: Optional[str] = None

    def __post_init__(self) -> None:
        if not _is_nonempty_str(self.sku_name):
            raise TacticCostCacheError("E_CACHE_INVALID_KEY", f"sku_name must be non-empty str, got {self.sku_name!r}")
        try:
            canon_op = canonical_op_kind(self.op_kind)
        except ValueError as exc:
            raise TacticCostCacheError("E_CACHE_INVALID_KEY", str(exc)) from exc
        object.__setattr__(self, "op_kind", canon_op)

        if not _is_nonempty_str(self.tactic_id):
            raise TacticCostCacheError("E_CACHE_INVALID_KEY", f"tactic_id must be non-empty str, got {self.tactic_id!r}")
        if not _is_nonempty_str(self.shape_key):
            raise TacticCostCacheError("E_CACHE_INVALID_KEY", f"shape_key must be non-empty str, got {self.shape_key!r}")
        if not _is_nonempty_str(self.ca_preset):
            raise TacticCostCacheError("E_CACHE_INVALID_KEY", f"ca_preset must be non-empty str, got {self.ca_preset!r}")

        eff_sku_sha = self.sku_sha256 if self.sku_sha256 != "" else get_default_sku_sha256()
        eff_isa_sha = self.isa_sha256 if self.isa_sha256 != "" else get_default_isa_sha256()
        if not _is_valid_hex64(eff_sku_sha):
            raise TacticCostCacheError(
                "E_CACHE_INVALID_HASH", f"sku_sha256 must be 64-char lowercase hex, got {eff_sku_sha!r}"
            )
        if not _is_valid_hex64(eff_isa_sha):
            raise TacticCostCacheError(
                "E_CACHE_INVALID_HASH", f"isa_sha256 must be 64-char lowercase hex, got {eff_isa_sha!r}"
            )
        object.__setattr__(self, "sku_sha256", eff_sku_sha)
        object.__setattr__(self, "isa_sha256", eff_isa_sha)

        if not _is_strict_pos_int(self.ca_cycles):
            raise TacticCostCacheError(
                "E_CACHE_POISON_CYCLES",
                f"ca_cycles must be exact positive int (not bool/float), got {self.ca_cycles!r} ({type(self.ca_cycles).__name__})",
            )
        if not _is_finite_number(self.est_mfu) or not (0.0 <= float(self.est_mfu) <= 1.0):
            raise TacticCostCacheError(
                "E_CACHE_POISON_METRIC", f"est_mfu must be finite float in [0.0, 1.0], got {self.est_mfu!r}"
            )
        object.__setattr__(self, "est_mfu", float(self.est_mfu))
        if not _is_finite_number(self.pct_of_roofline) or float(self.pct_of_roofline) < 0.0:
            raise TacticCostCacheError(
                "E_CACHE_POISON_METRIC",
                f"pct_of_roofline must be finite float >= 0.0, got {self.pct_of_roofline!r}",
            )
        object.__setattr__(self, "pct_of_roofline", float(self.pct_of_roofline))

        eff_bn = self.bottleneck if self.bottleneck is not None else self.bottleneck_class
        if not isinstance(eff_bn, str) or eff_bn not in VALID_BOTTLENECK_CLASSES:
            raise TacticCostCacheError(
                "E_CACHE_POISON_BOTTLENECK",
                f"bottleneck_class must be one of {sorted(VALID_BOTTLENECK_CLASSES)}, got {eff_bn!r}",
            )
        object.__setattr__(self, "bottleneck_class", eff_bn)
        object.__setattr__(self, "bottleneck", eff_bn)

        if self.tail_sentinel_0xde_ok is not True:
            raise TacticCostCacheError(
                "E_CACHE_POISON_SENTINEL",
                f"tail_sentinel_0xde_ok must be True, got {self.tail_sentinel_0xde_ok!r}",
            )

        if isinstance(self.verified_backends, str) or not isinstance(self.verified_backends, Sequence):
            raise TacticCostCacheError(
                "E_CACHE_POISON_BACKENDS",
                f"verified_backends must be non-empty sequence of non-empty strings, got {self.verified_backends!r}",
            )
        vb = tuple(self.verified_backends)
        if len(vb) == 0 or not all(_is_nonempty_str(b) for b in vb):
            raise TacticCostCacheError(
                "E_CACHE_POISON_BACKENDS",
                f"verified_backends must be non-empty sequence of non-empty strings, got {self.verified_backends!r}",
            )
        object.__setattr__(self, "verified_backends", vb)

        if not isinstance(self.source_plugin, str) or not self.source_plugin.strip():
            raise TacticCostCacheError(
                "E_CACHE_POISON_META", f"source_plugin must be non-empty str, got {self.source_plugin!r}"
            )
        if not isinstance(self.timestamp_utc, str):
            raise TacticCostCacheError(
                "E_CACHE_POISON_META", f"timestamp_utc must be str, got {self.timestamp_utc!r}"
            )
        if not self.timestamp_utc:
            object.__setattr__(
                self,
                "timestamp_utc",
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )

    @property
    def key_tuple(self) -> CacheKey7:
        return (
            self.sku_name,
            self.sku_sha256,
            self.isa_sha256,
            self.ca_preset,
            self.op_kind,
            self.shape_key,
            self.tactic_id,
        )

    @property
    def disk_key(self) -> str:
        return format_cache_disk_key(
            self.sku_name,
            self.sku_sha256,
            self.isa_sha256,
            self.ca_preset,
            self.op_kind,
            self.shape_key,
            self.tactic_id,
        )

    def to_disk_dict(self) -> Dict[str, Any]:
        return {
            "key": {
                "sku_name": self.sku_name,
                "sku_sha256": self.sku_sha256,
                "isa_sha256": self.isa_sha256,
                "ca_preset": self.ca_preset,
                "op_kind": self.op_kind,
                "shape_key": self.shape_key,
                "tactic_id": self.tactic_id,
            },
            "ca_cycles": self.ca_cycles,
            "est_mfu": self.est_mfu,
            "pct_of_roofline": self.pct_of_roofline,
            "bottleneck_class": self.bottleneck_class,
            "verified_backends": list(self.verified_backends),
            "tail_sentinel_0xde_ok": self.tail_sentinel_0xde_ok,
            "source_plugin": self.source_plugin,
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_disk_dict(cls, outer_key: str, raw_entry: Any) -> "CalibratedTacticCost":
        """Strictly parse and poison-check a single v1.0 disk entry."""
        if not isinstance(raw_entry, dict):
            raise TacticCostCacheError(
                "E_CACHE_POISON_ENTRY", f"Entry {outer_key!r} must be a JSON object, got {type(raw_entry).__name__}"
            )
        key_obj = raw_entry.get("key")
        if not isinstance(key_obj, dict):
            raise TacticCostCacheError("E_CACHE_POISON_ENTRY", f"Entry {outer_key!r} missing 'key' object")
        req_key_fields = ("sku_name", "sku_sha256", "isa_sha256", "ca_preset", "op_kind", "shape_key", "tactic_id")
        for kf in req_key_fields:
            if not _is_nonempty_str(key_obj.get(kf)):
                raise TacticCostCacheError(
                    "E_CACHE_POISON_KEY", f"Entry {outer_key!r} key.{kf} must be non-empty str"
                )
        raw_op = key_obj["op_kind"]
        canon_op = canonical_op_kind(raw_op)
        if raw_op != canon_op:
            raise TacticCostCacheError(
                "E_CACHE_NONCANONICAL_OP",
                f"Entry {outer_key!r} key.op_kind={raw_op!r} is not canonical ({canon_op!r})",
            )
        sku_sha = key_obj["sku_sha256"]
        isa_sha = key_obj["isa_sha256"]
        if not (_is_valid_hex64(sku_sha) and _is_valid_hex64(isa_sha)):
            raise TacticCostCacheError(
                "E_CACHE_INVALID_HASH",
                f"Entry {outer_key!r} has invalid 64-hex sku_sha256/isa_sha256",
            )

        expected_outer = format_cache_disk_key(
            key_obj["sku_name"],
            sku_sha,
            isa_sha,
            key_obj["ca_preset"],
            canon_op,
            key_obj["shape_key"],
            key_obj["tactic_id"],
        )
        if outer_key != expected_outer:
            raise TacticCostCacheError(
                "E_CACHE_KEY_MISMATCH",
                f"Outer disk key {outer_key!r} mismatches inner key object {expected_outer!r}",
            )

        if "ca_cycles" not in raw_entry or not _is_strict_pos_int(raw_entry["ca_cycles"]):
            raise TacticCostCacheError(
                "E_CACHE_POISON_CYCLES",
                f"Entry {outer_key!r} has invalid ca_cycles={raw_entry.get('ca_cycles')!r}",
            )
        if raw_entry.get("tail_sentinel_0xde_ok") is not True:
            raise TacticCostCacheError(
                "E_CACHE_POISON_SENTINEL",
                f"Entry {outer_key!r} tail_sentinel_0xde_ok must be True, got {raw_entry.get('tail_sentinel_0xde_ok')!r}",
            )
        if "est_mfu" not in raw_entry or not _is_finite_number(raw_entry["est_mfu"]):
            raise TacticCostCacheError("E_CACHE_POISON_METRIC", f"Entry {outer_key!r} invalid est_mfu")
        if "pct_of_roofline" not in raw_entry or not _is_finite_number(raw_entry["pct_of_roofline"]):
            raise TacticCostCacheError("E_CACHE_POISON_METRIC", f"Entry {outer_key!r} invalid pct_of_roofline")
        vb = raw_entry.get("verified_backends")
        if not isinstance(vb, list) or len(vb) == 0 or not all(_is_nonempty_str(b) for b in vb):
            raise TacticCostCacheError(
                "E_CACHE_POISON_BACKENDS", f"Entry {outer_key!r} verified_backends must be non-empty list[str]"
            )
        ts = raw_entry.get("timestamp_utc")
        if not _is_nonempty_str(ts):
            raise TacticCostCacheError("E_CACHE_POISON_META", f"Entry {outer_key!r} missing timestamp_utc")
        sp = raw_entry.get("source_plugin")
        if not _is_nonempty_str(sp):
            raise TacticCostCacheError("E_CACHE_POISON_META", f"Entry {outer_key!r} missing source_plugin")

        return cls(
            sku_name=key_obj["sku_name"],
            op_kind=canon_op,
            tactic_id=key_obj["tactic_id"],
            shape_key=key_obj["shape_key"],
            ca_cycles=raw_entry["ca_cycles"],
            est_mfu=float(raw_entry["est_mfu"]),
            pct_of_roofline=float(raw_entry["pct_of_roofline"]),
            bottleneck_class=raw_entry.get("bottleneck_class", ""),
            sku_sha256=sku_sha,
            isa_sha256=isa_sha,
            ca_preset=key_obj["ca_preset"],
            verified_backends=tuple(vb),
            tail_sentinel_0xde_ok=True,
            source_plugin=sp,
            timestamp_utc=ts,
        )


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON deterministically to a same-dir .tmp file, flush + fsync, then os.replace."""
    abs_target = path.resolve()
    abs_target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{abs_target.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    tmp_path = abs_target.parent / tmp_name
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, abs_target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _parse_existing_file_strict(path: Path) -> Dict[CacheKey7, CalibratedTacticCost]:
    """Strictly parse and validate EVERY entry of an existing cache file for write-guard checks."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TacticCostCacheError("E_CACHE_IO_ERROR", f"Cannot read existing cache {path}: {exc}") from exc
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise TacticCostCacheError("E_CACHE_CORRUPT_JSON", f"Corrupt JSON in {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise TacticCostCacheError(
            "E_CACHE_CORRUPT_CONTAINER", f"Cache {path} top-level must be JSON object, got {type(doc).__name__}"
        )
    if doc.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise TacticCostCacheError(
            "E_CACHE_SCHEMA_MISMATCH",
            f"Cache {path} schema_version={doc.get('schema_version')!r} != {CACHE_SCHEMA_VERSION!r}",
        )
    raw_entries = doc.get("entries")
    if not isinstance(raw_entries, dict):
        raise TacticCostCacheError(
            "E_CACHE_CORRUPT_CONTAINER",
            f"Cache {path} 'entries' must be JSON object, got {type(raw_entries).__name__}",
        )
    parsed: Dict[CacheKey7, CalibratedTacticCost] = {}
    for outer_key, raw_entry in raw_entries.items():
        rec = CalibratedTacticCost.from_disk_dict(outer_key, raw_entry)
        parsed[rec.key_tuple] = rec
    return parsed


class _ClassOrInstanceMethod:
    """Descriptor allowing upsert_and_save_atomic to be called on class OR instance."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn

    def __get__(self, obj: Any, owner: Any) -> Callable[..., Any]:
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            return self._fn(owner, obj, *args, **kwargs)

        return _wrapper


class TacticCostCache:
    """Deterministic 7-tuple CA-calibrated tactic cost cache (v1.0)."""

    schema_version: str = CACHE_SCHEMA_VERSION

    def __init__(
        self,
        entries: Optional[Dict[CacheKey7, CalibratedTacticCost]] = None,
        *,
        load_warnings: Sequence[str] = (),
        stale_hash_count: int = 0,
    ) -> None:
        self._entries: Dict[CacheKey7, CalibratedTacticCost] = dict(entries or {})
        self.load_warnings: List[str] = list(load_warnings)
        self.stale_hash_count: int = int(stale_hash_count)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> Dict[CacheKey7, CalibratedTacticCost]:
        return dict(self._entries)

    @staticmethod
    def make_key(
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        *,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: str = "asic",
    ) -> CacheKey7:
        canon_op = canonical_op_kind(op_kind)
        eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
        eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
        return (sku_name, eff_sku_sha, eff_isa_sha, ca_preset, canon_op, shape_key, tactic_id)

    def put(self, record: CalibratedTacticCost) -> None:
        if not isinstance(record, CalibratedTacticCost):
            raise TacticCostCacheError(
                "E_CACHE_INVALID_RECORD", f"Expected CalibratedTacticCost, got {type(record).__name__}"
            )
        self._entries[record.key_tuple] = record

    def get(
        self,
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        *,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: str = "asic",
    ) -> Optional[CalibratedTacticCost]:
        canon_op = canonical_op_kind(op_kind)
        eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
        eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
        key: CacheKey7 = (sku_name, eff_sku_sha, eff_isa_sha, ca_preset, canon_op, shape_key, tactic_id)
        hit = self._entries.get(key)
        if hit is not None:
            # Defense-in-depth: re-verify full 64-char hash equality and positive int cycles
            if (
                hit.sku_sha256 == eff_sku_sha
                and hit.isa_sha256 == eff_isa_sha
                and _is_strict_pos_int(hit.ca_cycles)
                and hit.tail_sentinel_0xde_ok is True
            ):
                return hit
            return None
        return None

    def count_stale_entries(
        self,
        *,
        sku_name: Optional[str] = None,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: Optional[str] = None,
    ) -> int:
        """Count loaded valid entries whose environment fingerprint mismatches active target."""
        eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
        eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
        count = 0
        for rec in self._entries.values():
            if (
                (sku_name is not None and rec.sku_name != sku_name)
                or rec.sku_sha256 != eff_sku_sha
                or rec.isa_sha256 != eff_isa_sha
                or (ca_preset is not None and rec.ca_preset != ca_preset)
            ):
                count += 1
        return count

    def resolve_cycles(
        self,
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        analytical_cycles: int,
        *,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: str = "asic",
    ) -> Tuple[int, str]:
        """Return (cycles, source) preferring CA-measured cache over analytical estimate."""
        hit = self.get(
            sku_name,
            op_kind,
            tactic_id,
            shape_key,
            sku_sha256=sku_sha256,
            isa_sha256=isa_sha256,
            ca_preset=ca_preset,
        )
        if hit is not None:
            return hit.ca_cycles, "ca_cache"
        return analytical_cycles, "analytical"

    def to_payload(self) -> Dict[str, Any]:
        entries_dict: Dict[str, Any] = {}
        for _, rec in sorted(self._entries.items(), key=lambda kv: kv[1].disk_key):
            entries_dict[rec.disk_key] = rec.to_disk_dict()
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "entries": entries_dict,
        }

    def save(self, path: Union[str, Path]) -> None:
        """Atomically persist all in-memory entries as TacticCostCache v1.0 JSON."""
        _atomic_write_json(Path(path), self.to_payload())

    @_ClassOrInstanceMethod
    def upsert_and_save_atomic(
        cls: type,
        instance: Optional["TacticCostCache"],
        path: Union[str, Path],
        entry: CalibratedTacticCost,
    ) -> "TacticCostCache":
        """Atomically merge `entry` into `path`, refusing to overwrite corrupt/poisoned files.

        - If `path` does not exist: creates new v1.0 cache file atomically.
        - If `path` exists: strictly validates entire existing file; on ANY corruption,
          schema mismatch, or poisoned entry, raises `TacticCostCacheError` WITHOUT touching
          `path` (byte-for-byte preserved).
        - On valid existing file: preserves all sibling SKU/preset/op entries, upserts `entry`,
          and commits via same-directory `.tmp` + `flush` + `os.fsync` + `os.replace`.
        """
        if not isinstance(entry, CalibratedTacticCost):
            raise TacticCostCacheError(
                "E_CACHE_INVALID_RECORD", f"Expected CalibratedTacticCost, got {type(entry).__name__}"
            )
        p = Path(path)
        merged: Dict[CacheKey7, CalibratedTacticCost] = {}
        if p.exists():
            merged = _parse_existing_file_strict(p)
        merged[entry.key_tuple] = entry
        result_cache = cls(entries=merged)
        _atomic_write_json(p, result_cache.to_payload())
        if instance is not None:
            instance._entries = dict(merged)
        return result_cache

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        sku_name: Optional[str] = None,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: Optional[str] = None,
        emit_stderr_warnings: bool = False,
    ) -> "TacticCostCache":
        """Load TacticCostCache v1.0 with poison defense, graceful fallback, and stale_hash_count.

        - Container corruption / missing file / wrong `schema_version`: records warning in
          `load_warnings` (and optionally `stderr`) and falls back gracefully to empty cache.
        - Per-entry strong-type poisoning (`bool`/float/non-positive `ca_cycles`,
          `tail_sentinel_0xde_ok != True`, invalid `bottleneck_class`, key mismatch):
          skips only the poisoned entry, logs deterministic warning, keeps valid siblings.
        - Fingerprint mismatch (`sku_name / sku_sha256 / isa_sha256 / ca_preset`):
          never spams `stderr`; accumulates `stale_hash_count` for `3.2c` summary reporting.
        """
        p = Path(path)
        warnings: List[str] = []

        def _warn(msg: str) -> None:
            warnings.append(msg)
            if emit_stderr_warnings:
                print(msg, file=sys.stderr)

        if not p.exists():
            _warn(f"[CACHE_FILE_MISSING] TacticCostCache file does not exist: {p}")
            return cls(load_warnings=warnings)

        try:
            raw_text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            _warn(f"[CACHE_READ_ERROR] Failed reading TacticCostCache {p}: {exc}")
            return cls(load_warnings=warnings)

        try:
            doc = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            _warn(f"[CACHE_CORRUPT_JSON] Corrupt JSON in TacticCostCache {p}: {exc}")
            return cls(load_warnings=warnings)

        if not isinstance(doc, dict):
            _warn(f"[CACHE_CORRUPT_CONTAINER] TacticCostCache {p} top-level must be dict, got {type(doc).__name__}")
            return cls(load_warnings=warnings)

        if doc.get("schema_version") != CACHE_SCHEMA_VERSION:
            _warn(
                f"[CACHE_SCHEMA_MISMATCH] TacticCostCache {p} schema_version={doc.get('schema_version')!r} "
                f"!= {CACHE_SCHEMA_VERSION!r}; falling back to Level-1 analytical"
            )
            return cls(load_warnings=warnings)

        raw_entries = doc.get("entries")
        if not isinstance(raw_entries, dict):
            _warn(
                f"[CACHE_CORRUPT_CONTAINER] TacticCostCache {p} 'entries' must be dict, "
                f"got {type(raw_entries).__name__}"
            )
            return cls(load_warnings=warnings)

        eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
        eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
        parsed: Dict[CacheKey7, CalibratedTacticCost] = {}
        stale_count = 0

        for outer_key in sorted(raw_entries.keys()):
            raw_entry = raw_entries[outer_key]
            try:
                rec = CalibratedTacticCost.from_disk_dict(outer_key, raw_entry)
            except TacticCostCacheError as exc:
                _warn(f"[CACHE_POISON_SKIPPED] Skipped invalid entry {outer_key!r}: {exc}")
                continue
            parsed[rec.key_tuple] = rec
            if (
                (sku_name is not None and rec.sku_name != sku_name)
                or rec.sku_sha256 != eff_sku_sha
                or rec.isa_sha256 != eff_isa_sha
                or (ca_preset is not None and rec.ca_preset != ca_preset)
            ):
                stale_count += 1

        return cls(entries=parsed, load_warnings=warnings, stale_hash_count=stale_count)


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "VALID_BOTTLENECK_CLASSES",
    "CacheKey7",
    "TacticCostCacheError",
    "CalibratedTacticCost",
    "TacticCostCache",
    "format_cache_disk_key",
    "get_default_sku_sha256",
    "get_default_isa_sha256",
    "canonical_op_kind",
    "canonical_shape_key",
    "compute_canonical_jsonc_sha256",
]
