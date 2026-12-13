"""Refresh upstream canonical LF SHA-256 checksums in Phase 4A/4B/5 input locks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from rfie.config import REPO_ROOT

_LOCK_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    "4a": ("results/phase4/phase4a_input_lock.json", ("phase1_inputs", "phase3_inputs")),
    "4b": ("results/phase4/phase4b_input_lock.json", ("consumed_inputs",)),
    "5": ("results/phase5/phase5_input_lock.json", ("consumed_inputs",)),
}


_BINARY_EXTENSIONS = frozenset({".npz", ".parquet", ".png", ".zip", ".pt", ".npy"})
_TEXT_EXTENSIONS = frozenset({".json", ".csv", ".md", ".txt"})


def canonical_lf_sha256(path: Path) -> str:
    """Compute raw-byte SHA-256 for binaries and LF-normalized SHA-256 for text/JSON/CSV."""
    raw = path.read_bytes()
    suf = path.suffix.lower()
    if suf not in _BINARY_EXTENSIONS and suf in _TEXT_EXTENSIONS:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def refresh_stage_lock(stage: str, *, root: Path = REPO_ROOT) -> list[tuple[str, str, str]]:
    """Recompute upstream SHA-256s in the target stage lock file without touching manifests."""
    if stage not in _LOCK_MAP:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {tuple(_LOCK_MAP)}")
    rel_lock, sections = _LOCK_MAP[stage]
    lock_path = root / rel_lock
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing stage lock file: {lock_path}")

    data: dict[str, Any] = json.loads(lock_path.read_text(encoding="utf-8"))
    changes: list[tuple[str, str, str]] = []
    for sec in sections:
        block = data.get(sec, {})
        for key, meta in block.items():
            rel = str(meta["relpath"])
            target = root / rel
            if not target.is_file():
                raise FileNotFoundError(f"Missing upstream artifact ({sec}.{key}): {target}")
            old_sha = str(meta.get("sha256", ""))
            new_sha = canonical_lf_sha256(target)
            meta["sha256"] = new_sha
            if "size_bytes" in meta:
                meta["size_bytes"] = int(target.stat().st_size)
            if "row_count" in meta and target.suffix.lower() == ".parquet":
                meta["row_count"] = int(pq.read_metadata(target).num_rows)
            changes.append((f"{sec}.{key}", old_sha, new_sha))

    lock_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return changes


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh stage input lock SHA-256 checksums.")
    parser.add_argument("--stage", required=True, choices=("4a", "4b", "5"))
    args = parser.parse_args()
    for name, old_s, new_s in refresh_stage_lock(args.stage):
        status = "UNCHANGED" if old_s == new_s else "UPDATED"
        print(f"[{args.stage}] {name}: {status} {old_s[:12]} -> {new_s[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
