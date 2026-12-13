"""Domain-separated radiobiology calibration loader & strict Protocol A / C CV partitioners."""

from __future__ import annotations

import hashlib
import json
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
    observation_type: str = "direct_sf"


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


def _extract_year(raw_meta_json: str) -> int | None:
    """Extract ONLY explicit structured pub_year fields (zero regex guessing on IDs/DOIs)."""
    try:
        meta = json.loads(raw_meta_json)
        for k in ("year", "Year", "pub_year", "publication_year"):
            if k in meta and meta[k] is not None:
                y = int(float(str(meta[k])))
                if 1950 <= y <= 2030:
                    return y
    except Exception:
        pass
    return None


def split_direct_vs_derived_records(
    records: list[CalibrationRecord],
) -> tuple[list[CalibrationRecord], list[CalibrationRecord]]:
    """Separate direct dose-SF measurements from alpha/beta-derived 2-Gy summaries."""
    direct = [
        r for r in records
        if r.dose_gy is not None and r.surviving_fraction is not None and r.surviving_fraction > 0.0
    ]
    derived = [
        r for r in records
        if not (
            r.dose_gy is not None and r.surviving_fraction is not None
            and r.surviving_fraction > 0.0
        )
        and r.alpha_gy_inv is not None and r.beta_gy_inv2 is not None
    ]
    return direct, derived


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
        d_v = float(cols["dose_gy"][i]) if cols["dose_gy"][i] is not None else None
        sf_v = (
            float(cols["surviving_fraction"][i])
            if cols["surviving_fraction"][i] is not None else None
        )
        obs_t = "direct_sf" if (d_v is not None and sf_v is not None and sf_v > 0.0) else "derived_ab"  # noqa: E501
        recs.append(CalibrationRecord(
            record_content_hash=str(cols["record_content_hash"][i]),
            experiment_identity_key=str(cols["experiment_identity_key"][i]),
            evidence_domain=str(cols["evidence_domain"][i]),
            source_registry=str(cols["source_registry"][i]),
            source_doi_or_id=str(cols["source_doi_or_id"][i]),
            cell_line_or_cohort=str(cols["cell_line_or_cohort"][i]),
            endpoint_type=str(cols["endpoint_type"][i]),
            dose_gy=d_v,
            alpha_gy_inv=(
                float(cols["alpha_gy_inv"][i]) if cols["alpha_gy_inv"][i] is not None else None
            ),
            beta_gy_inv2=(
                float(cols["beta_gy_inv2"][i]) if cols["beta_gy_inv2"][i] is not None else None
            ),
            surviving_fraction=sf_v,
            pub_year=_extract_year(str(cols["raw_metadata_json"][i])),
            strict_photon_confirmed=spc,
            observation_type=obs_t,
        ))
    assert_single_domain_records(recs, "in_vitro")
    return lock, recs


def protocol_a_chronological_splits(
    records: list[CalibrationRecord], *, n_splits: int = 3
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Protocol A strict year-blocked expanding-window splits (train_max_year < val_min_year)."""
    n = len(records)
    by_year: dict[int, list[int]] = {}
    for i, r in enumerate(records):
        if r.pub_year is not None and r.pub_year > 0:
            by_year.setdefault(int(r.pub_year), []).append(i)
    uniq_years = sorted(by_year.keys())
    n_known = sum(len(v) for v in by_year.values())
    if n_known < 20 or len(uniq_years) < n_splits + 1:
        return [], {
            "protocol": "Protocol_A_Year_Blocked_Verified_Subset_Only",
            "status": "SKIPPED_INSUFFICIENT_VERIFIED_PUB_YEARS",
            "n_records_total": n,
            "records_with_pub_year": n_known,
            "records_excluded_no_verified_pub_year": n - n_known,
            "unique_verified_years": len(uniq_years),
            "year_min": uniq_years[0] if uniq_years else None,
            "year_max": uniq_years[-1] if uniq_years else None,
            "n_splits": 0,
            "split_cutoff_years": [],
        }

    edges = np.linspace(0, len(uniq_years), n_splits + 2, dtype=int)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    cutoffs: list[dict[str, int]] = []
    for k in range(1, n_splits + 1):
        tr_yrs = uniq_years[: int(edges[k])]
        va_yrs = uniq_years[int(edges[k]) : int(edges[k + 1])]
        if not tr_yrs or not va_yrs:
            continue
        assert max(tr_yrs) < min(va_yrs), "Year-blocked Protocol A leakage"
        tr = np.asarray(sorted(idx for y in tr_yrs for idx in by_year[y]), dtype=int)
        va = np.asarray(sorted(idx for y in va_yrs for idx in by_year[y]), dtype=int)
        splits.append((tr, va))
        cutoffs.append({
            "split": len(splits),
            "train_max_year": max(tr_yrs),
            "val_min_year": min(va_yrs),
            "val_max_year": max(va_yrs),
            "n_train": int(tr.size),
            "n_val": int(va.size),
        })
    return splits, {
        "protocol": "Protocol_A_Year_Blocked_Verified_Subset_Only",
        "status": "ACTIVE",
        "n_records_total": n,
        "records_with_pub_year": n_known,
        "records_excluded_no_verified_pub_year": n - n_known,
        "unique_verified_years": len(uniq_years),
        "year_min": uniq_years[0],
        "year_max": uniq_years[-1],
        "n_splits": len(splits),
        "split_cutoff_years": cutoffs,
    }


def _group_components(
    records: list[CalibrationRecord], *, include_cell_line: bool, cell_line_only: bool = False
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
        keys: list[str] = []
        if not cell_line_only:
            keys.extend([f"exp:{r.experiment_identity_key}", f"doi:{r.source_doi_or_id}"])
        if (include_cell_line or cell_line_only) and r.cell_line_or_cohort and r.cell_line_or_cohort != "NA":  # noqa: E501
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


def _pack_folds_from_comps(
    n: int, comps: list[list[int]], n_folds: int
) -> list[tuple[np.ndarray, np.ndarray]]:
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
    return folds


def protocol_c_grouped_folds(
    records: list[CalibrationRecord], *, n_folds: int = 5, max_comp_frac: float = 0.25
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Protocol C tripartite entity-graph grouped CV with honest fallback naming."""
    n = len(records)
    comps = _group_components(records, include_cell_line=True)
    max_frac = float(len(comps[0]) / max(n, 1)) if comps else 0.0
    fallback = "NONE"
    proto_name = "Protocol_C_Tripartite_Grouped"
    if max_frac > max_comp_frac:
        comps = _group_components(records, include_cell_line=False)
        fallback = "C1_C2_EXPERIMENT_AND_DOI_ONLY"
        proto_name = "Protocol_C_Fallback_Experiment_DOI_Grouped_No_CellLine_Holdout"

    folds = _pack_folds_from_comps(n, comps, n_folds)
    return folds, {
        "protocol": proto_name,
        "n_records": n,
        "n_folds": len(folds),
        "tripartite_largest_component_frac": round(max_frac, 6),
        "fallback_triggered": fallback != "NONE",
        "fallback_mode": fallback,
        "effective_n_components": len(comps),
        "effective_largest_component_frac": round(len(comps[0]) / max(n, 1), 6) if comps else 0.0,
    }


def protocol_c_cellline_holdout(
    records: list[CalibrationRecord], *, n_folds: int = 5
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Parallel cell-line-grouped holdout sensitivity (zero cell-line overlap)."""
    n = len(records)
    comps = _group_components(records, include_cell_line=True, cell_line_only=True)
    folds = _pack_folds_from_comps(n, comps, n_folds)
    return folds, {
        "protocol": "Protocol_C_CellLine_Holdout_Sensitivity",
        "n_records": n,
        "n_folds": len(folds),
        "n_cell_line_groups": len(comps),
        "largest_cell_line_frac": round(len(comps[0]) / max(n, 1), 6) if comps else 0.0,
    }
