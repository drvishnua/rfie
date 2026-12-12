"""Domain-separated radiobiology calibration loader & Protocol A / C CV partitioners."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rfie.config import REPO_ROOT

DEFAULT_PHASE4A_LOCK: Path = REPO_ROOT / "results" / "phase4" / "phase4a_input_lock.json"
VALID_DOMAINS: frozenset[str] = frozenset({"in_vitro", "in_vivo", "human_clinical"})


@dataclass(frozen=True)
class CalibrationRecord:
    """Single validated radiobiology record for Protocol A/C calibration."""

    record_content_hash: str
    experiment_identity_key: str
    evidence_domain: str
    source_registry: str
    source_doi_or_id: str
    cell_line_or_cohort: str
    endpoint_type: str
    dose_gy: float | None
    alpha_gy_inv: float | None
    beta_gy_inv2: float | None
    surviving_fraction: float | None
    pub_year: int | None
    strict_photon_confirmed: bool


def load_phase4a_input_lock(lock_path: Path | None = None) -> dict[str, Any]:
    """Load frozen Phase 4A input and decision lock JSON."""
    lp = lock_path or DEFAULT_PHASE4A_LOCK
    if not lp.is_file():
        raise RuntimeError(f"Missing Phase 4A input lock: {lp}")
    return dict(json.loads(lp.read_text(encoding="utf-8")))


def assert_single_domain_records(records: list[CalibrationRecord], expected: str) -> None:
    """Raise ValueError if any record violates strict single-evidence-domain isolation."""
    if expected not in VALID_DOMAINS:
        raise ValueError(f"Invalid evidence domain: {expected!r}")
    seen = {r.evidence_domain for r in records}
    if not seen:
        raise ValueError("Empty calibration record set")
    if seen != {expected}:
        raise ValueError(
            f"Cross-domain pooling prohibited: expected {{{expected!r}}}, got {sorted(seen)}"
        )


_PIDE_YR_RE = re.compile(r":[^:]*?(\d{2})[a-z]?$")
_DOI_YR_RE = re.compile(r"(?:^|[^0-9])(19[5-9]\d|20[0-2]\d)(?:[^0-9]|$)")


def _extract_year(
    raw_meta_json: str, source_registry: str = "", source_doi_or_id: str = ""
) -> int | None:
    try:
        meta = json.loads(raw_meta_json)
        for k in ("year", "Year", "pub_year", "publication_year"):
            if k in meta and meta[k] is not None:
                y = int(float(str(meta[k])))
                if 1950 <= y <= 2030:
                    return y
    except Exception:
        pass
    sid = source_doi_or_id.strip()
    if source_registry == "pide":
        m = _PIDE_YR_RE.search(sid)
        if m:
            yy = int(m.group(1))
            return (1900 + yy) if yy >= 50 else (2000 + yy)
    elif source_registry == "storedb_hrs_irr" and not sid.lower().startswith("pmid:"):
        m = _DOI_YR_RE.search(sid)
        if m:
            return int(m.group(1))
    return None


def load_in_vitro_calibration_records(
    lock_path: Path | None = None,
    *,
    strict_photon_only: bool = True,
) -> tuple[dict[str, Any], list[CalibrationRecord]]:
    """Load & verify Phase 1 in_vitro_registry.parquet against phase4a_input_lock.json."""
    lock = load_phase4a_input_lock(lock_path)
    meta = lock["phase1_inputs"]["in_vitro_registry_parquet"]
    p_path = REPO_ROOT / str(meta["relpath"])
    if not p_path.is_file():
        raise RuntimeError(f"Missing Phase 1 calibration Parquet: {p_path}")
    raw = p_path.read_bytes()
    if len(raw) != int(meta["size_bytes"]):
        raise RuntimeError(f"Calibration Parquet size mismatch: {len(raw)} != {meta['size_bytes']}")
    sha = hashlib.sha256(raw).hexdigest()
    if sha != str(meta["sha256"]):
        raise RuntimeError(f"Calibration Parquet SHA-256 mismatch: {sha} != {meta['sha256']}")

    tbl = pq.read_table(p_path)
    if int(tbl.num_rows) != int(meta["row_count"]):
        raise RuntimeError(f"Calibration row count mismatch: {tbl.num_rows} != {meta['row_count']}")

    cols = {c: tbl.column(c).to_pylist() for c in tbl.column_names}
    recs: list[CalibrationRecord] = []
    for i in range(int(tbl.num_rows)):
        spc = bool(cols["strict_photon_confirmed"][i])
        if strict_photon_only and not spc:
            continue
        recs.append(CalibrationRecord(
            record_content_hash=str(cols["record_content_hash"][i]),
            experiment_identity_key=str(cols["experiment_identity_key"][i]),
            evidence_domain=str(cols["evidence_domain"][i]),
            source_registry=str(cols["source_registry"][i]),
            source_doi_or_id=str(cols["source_doi_or_id"][i]),
            cell_line_or_cohort=str(cols["cell_line_or_cohort"][i]),
            endpoint_type=str(cols["endpoint_type"][i]),
            dose_gy=float(cols["dose_gy"][i]) if cols["dose_gy"][i] is not None else None,
            alpha_gy_inv=(
                float(cols["alpha_gy_inv"][i]) if cols["alpha_gy_inv"][i] is not None else None
            ),
            beta_gy_inv2=(
                float(cols["beta_gy_inv2"][i]) if cols["beta_gy_inv2"][i] is not None else None
            ),
            surviving_fraction=(
                float(cols["surviving_fraction"][i])
                if cols["surviving_fraction"][i] is not None else None
            ),
            pub_year=_extract_year(
                str(cols["raw_metadata_json"][i]),
                str(cols["source_registry"][i]),
                str(cols["source_doi_or_id"][i]),
            ),
            strict_photon_confirmed=spc,
        ))
    assert_single_domain_records(recs, "in_vitro")
    return lock, recs


def protocol_a_chronological_splits(
    records: list[CalibrationRecord], *, n_splits: int = 3
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Protocol A expanding-window chronological walk-forward splits by publication year."""
    n = len(records)
    years = np.array([r.pub_year if r.pub_year is not None else -1 for r in records], dtype=int)
    known = years > 0
    n_known = int(known.sum())
    if n_known >= 20:
        dated = np.where(known)[0]
        order = dated[np.argsort(years[dated], kind="mergesort")]
    else:
        order = np.arange(n, dtype=int)
    m_ord = int(order.size)
    edges = np.linspace(0, m_ord, n_splits + 2, dtype=int)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    cutoffs: list[dict[str, int]] = []
    for k in range(1, n_splits + 1):
        tr = order[: int(edges[k])]
        va = order[int(edges[k]) : int(edges[k + 1])]
        if tr.size > 0 and va.size > 0:
            splits.append((tr, va))
            if n_known >= 20:
                cutoffs.append({
                    "split": len(splits),
                    "train_max_year": int(np.max(years[tr])),
                    "val_min_year": int(np.min(years[va])),
                    "val_max_year": int(np.max(years[va])),
                    "n_train": int(tr.size),
                    "n_val": int(va.size),
                })
    return splits, {
        "protocol": "Protocol_A_Chronological",
        "n_records_total": n,
        "records_with_pub_year": n_known,
        "records_excluded_no_pub_year": n - n_known,
        "year_min": int(np.min(years[known])) if n_known > 0 else None,
        "year_max": int(np.max(years[known])) if n_known > 0 else None,
        "n_splits": len(splits),
        "split_cutoff_years": cutoffs,
    }


def _group_components(
    records: list[CalibrationRecord], *, include_cell_line: bool
) -> list[list[int]]:
    n = len(records)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    ent_first: dict[str, int] = {}
    for i, r in enumerate(records):
        keys = [f"exp:{r.experiment_identity_key}", f"doi:{r.source_doi_or_id}"]
        if include_cell_line and r.cell_line_or_cohort and r.cell_line_or_cohort != "NA":
            keys.append(f"cell:{r.cell_line_or_cohort.strip().lower()}")
        for k in keys:
            if k in ent_first:
                _union(i, ent_first[k])
            else:
                ent_first[k] = i

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)
    return sorted(comps.values(), key=lambda c: (-len(c), c[0]))


def protocol_c_grouped_folds(
    records: list[CalibrationRecord], *, n_folds: int = 5, max_comp_frac: float = 0.25
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Protocol C tripartite entity-graph grouped CV with C1/C2 >25% hub fallback."""
    n = len(records)
    comps = _group_components(records, include_cell_line=True)
    max_frac = float(len(comps[0]) / max(n, 1)) if comps else 0.0
    fallback = "NONE"
    if max_frac > max_comp_frac:
        comps = _group_components(records, include_cell_line=False)
        fallback = "C1_C2_EXPERIMENT_AND_DOI_ONLY"

    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]
    for comp in comps:
        tgt = min(range(n_folds), key=lambda f: len(fold_bins[f]))
        fold_bins[tgt].extend(comp)

    all_idx = set(range(n))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        va = np.asarray(sorted(fold_bins[f]), dtype=int)
        tr = np.asarray(sorted(all_idx - set(fold_bins[f])), dtype=int)
        if tr.size > 0 and va.size > 0:
            folds.append((tr, va))

    return folds, {
        "protocol": "Protocol_C_Tripartite_Grouped",
        "n_records": n,
        "n_folds": len(folds),
        "tripartite_largest_component_frac": round(max_frac, 6),
        "fallback_triggered": fallback != "NONE",
        "fallback_mode": fallback,
        "effective_n_components": len(comps),
        "effective_largest_component_frac": round(len(comps[0]) / max(n, 1), 6) if comps else 0.0,
    }
