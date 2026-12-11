"""Tier A1 OpenKBP synthetic-plan ingestion and complete-contour auditing (Gate 10)."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from rfie.data.openkbp_baseline import (
    HnsccOarSpec,
    eval_s_std_d003cc_eqd2,
    eval_s_std_lkb_ntcp,
    load_hnscc_pure_oar_specs,
    summarize_baseline_s_std,
)

__all__ = [
    "MASK_FILES", "MASK_FILES_3OAR", "N_DVH_BINS", "REQUIRED_CASE_FILES",
    "HnsccOarSpec", "audit_openkbp_cohort", "build_phase5_3oar_sensitivity_cohort",
    "compute_d003cc_gy", "compute_equal_volume_dvh", "eval_s_std_lkb_ntcp",
    "ingest_openkbp_cohort", "load_hnscc_pure_oar_specs",
]

MASK_FILES: tuple[str, ...] = (
    "PTV70.csv", "Brainstem.csv", "SpinalCord.csv",
    "RightParotid.csv", "LeftParotid.csv", "Larynx.csv",
)
MASK_FILES_3OAR: tuple[str, ...] = MASK_FILES[:-1]
REQUIRED_CASE_FILES: tuple[str, ...] = ("dose.csv", *MASK_FILES, "voxel_dimensions.csv")
N_DVH_BINS: int = 20


def compute_d003cc_gy(doses_gy: NDArray[np.float64], voxel_vol_cc: float) -> float:
    """Compute exact D0.03cc (Gy) from voxel doses and voxel volume (cc)."""
    if doses_gy.size == 0:
        raise ValueError("Cannot compute D0.03cc for empty mask")
    if voxel_vol_cc <= 0.0 or not np.isfinite(voxel_vol_cc):
        raise ValueError(f"Invalid voxel volume (cc): {voxel_vol_cc}")
    d_desc = np.sort(doses_gy)[::-1]
    idx_f = max(0.0, min(float(d_desc.size - 1), (0.03 / voxel_vol_cc) - 1.0))
    lo = int(np.floor(idx_f))
    hi = int(np.ceil(idx_f))
    if lo == hi:
        return float(d_desc[lo])
    frac = idx_f - float(lo)
    return float((1.0 - frac) * d_desc[lo] + frac * d_desc[hi])


def compute_equal_volume_dvh(
    sparing_factors: NDArray[np.float64],
    n_bins: int = N_DVH_BINS,
) -> tuple[list[float], list[float]]:
    """Compute exact n_bins equal-volume (s_Ok, v_Ok) preserving mean sparing factor."""
    if sparing_factors.size == 0:
        raise ValueError("Cannot compute DVH for empty voxel array")
    sorted_s = np.sort(sparing_factors.astype(np.float64))
    n_vox = sorted_s.size
    if n_vox >= n_bins:
        chunks = np.array_split(sorted_s, n_bins)
        return [float(np.mean(ch)) for ch in chunks], [float(ch.size / n_vox) for ch in chunks]

    edges = np.linspace(0.0, float(n_vox), n_bins + 1)
    s_bins: list[float] = []
    v_bins = [1.0 / n_bins] * n_bins
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        acc = 0.0
        for idx in range(int(np.floor(lo)), min(n_vox, int(np.ceil(hi)))):
            overlap = min(hi, float(idx + 1)) - max(lo, float(idx))
            if overlap > 0.0:
                acc += overlap * float(sorted_s[idx])
        s_bins.append(acc / (hi - lo))
    return s_bins, v_bins


def _read_voxel_volume_cc(path: Path) -> float:
    # Voxel dims (dx, dy, dz) mm -> single-voxel volume strictly (dx * dy * dz) / 1000.0 cm^3.
    lines = path.read_text(encoding="utf-8").splitlines()
    vals = [float(line.strip()) for line in lines if line.strip()]
    if len(vals) != 3 or any(v <= 0.0 or not np.isfinite(v) for v in vals):
        raise ValueError(f"Invalid voxel_dimensions.csv at {path}")
    return float(vals[0] * vals[1] * vals[2] / 1000.0)


def _read_dose_map(path: Path) -> dict[int, float]:
    dose_map: dict[int, float] = {}
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            val = float(row[1])
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Non-finite or negative dose value {row[1]!r} in {path}")
            dose_map[int(row[0])] = val
    if not dose_map:
        raise ValueError(f"Empty dose.csv at {path}")
    return dose_map


def _read_mask_indices(path: Path) -> list[int]:
    with path.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        indices = [int(row[0]) for row in reader if row]
    if not indices:
        raise ValueError(f"Empty mask CSV at {path}")
    return indices


def _process_single_case(
    case_dir: Path,
    oar_specs: Mapping[str, HnsccOarSpec],
    *,
    include_larynx: bool = True,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate and extract DVH + S_std summary for one case, or return exclusion reasons."""
    mask_files = MASK_FILES if include_larynx else MASK_FILES_3OAR
    req_files = ("dose.csv", *mask_files, "voxel_dimensions.csv")
    reasons: list[str] = []
    for fname in req_files:
        fpath = case_dir / fname
        if not fpath.exists():
            reasons.append(f"missing_file:{fname}")
        elif fpath.stat().st_size == 0:
            reasons.append(f"empty_mask:{fname}")
    if reasons:
        return None, reasons

    try:
        voxel_vol_cc = _read_voxel_volume_cc(case_dir / "voxel_dimensions.csv")
    except ValueError:
        reasons.append("empty_mask:voxel_dimensions.csv")

    dose_map: dict[int, float] | None = None
    try:
        dose_map = _read_dose_map(case_dir / "dose.csv")
    except ValueError:
        reasons.append("non_finite_dose:dose.csv")

    masks: dict[str, list[int]] = {}
    for fname in mask_files:
        try:
            masks[fname] = _read_mask_indices(case_dir / fname)
        except ValueError:
            reasons.append(f"empty_mask:{fname}")

    if reasons:
        return None, reasons

    assert dose_map is not None
    # Sparse zero-fill: contoured voxel indices absent from dose.csv are explicitly zero-filled to
    # 0.0 Gy BEFORE computing median PTV dose, 20-bin equal-volume DVHs, and D0.03cc.
    ptv_doses = np.array([dose_map.get(idx, 0.0) for idx in masks["PTV70.csv"]], dtype=np.float64)
    d_ptv70_ref = float(np.median(ptv_doses))
    if not np.isfinite(d_ptv70_ref) or d_ptv70_ref <= 0.0:
        return None, ["zero_ptv_dose:PTV70.csv"]

    def oar_doses(fname: str) -> NDArray[np.float64]:
        # Explicit 0.0 Gy fill for contoured OAR voxels omitted from sparse dose.csv.
        return np.array([dose_map.get(idx, 0.0) for idx in masks[fname]], dtype=np.float64)

    rp_doses = oar_doses("RightParotid.csv")
    lp_doses = oar_doses("LeftParotid.csv")
    if float(np.mean(lp_doses)) <= float(np.mean(rp_doses)):
        contra_side, contra_doses = "LeftParotid", lp_doses
    else:
        contra_side, contra_doses = "RightParotid", rp_doses

    raw_oars: dict[str, NDArray[np.float64]] = {
        "spinal_cord": oar_doses("SpinalCord.csv"),
        "brainstem": oar_doses("Brainstem.csv"),
        "parotid_contralateral": contra_doses,
    }
    if include_larynx:
        raw_oars["larynx"] = oar_doses("Larynx.csv")

    oar_records: dict[str, dict[str, Any]] = {}
    all_feasible = True
    for oid, d_arr in raw_oars.items():
        spec = oar_specs[oid]
        s_bins, v_bins = compute_equal_volume_dvh(d_arr / d_ptv70_ref)
        ntcp, geud = eval_s_std_lkb_ntcp(s_bins, v_bins, spec)
        d003_raw = compute_d003cc_gy(d_arr, voxel_vol_cc)
        d003_eqd2 = eval_s_std_d003cc_eqd2(d003_raw / d_ptv70_ref, spec.rho_gy)
        feasible = (ntcp <= spec.tau) and (
            spec.d003cc_limit_gy is None or d003_eqd2 <= spec.d003cc_limit_gy
        )
        all_feasible = all_feasible and feasible
        oar_records[oid] = {
            "s_Ok": s_bins, "v_Ok": v_bins,
            "mean_dose_raw_gy": float(np.mean(d_arr)),
            "d003cc_raw_gy": d003_raw, "d003cc_s_std_eqd2_gy": d003_eqd2,
            "s_std_geud_gy": geud, "s_std_ntcp": ntcp, "s_std_feasible": feasible,
        }

    return {
        "case_id": case_dir.name, "voxel_vol_cc": voxel_vol_cc,
        "d_ptv70_median_gy": d_ptv70_ref, "contralateral_parotid_side": contra_side,
        "s_std_all_oars_feasible": all_feasible, "oars": oar_records,
    }, []


def _write_processed_parquet(cases: Sequence[dict[str, Any]], output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = {
        "case_id": [c["case_id"] for c in cases],
        "voxel_vol_cc": [c["voxel_vol_cc"] for c in cases],
        "d_ptv70_median_gy": [c["d_ptv70_median_gy"] for c in cases],
        "contralateral_parotid_side": [c["contralateral_parotid_side"] for c in cases],
        "s_std_all_oars_feasible": [c["s_std_all_oars_feasible"] for c in cases],
        "oars_json": [json.dumps(c["oars"], separators=(",", ":")) for c in cases],
    }
    pq.write_table(pa.Table.from_pydict(rows), str(output_path), compression="snappy")
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def _scan_and_write(
    train_pats_dir: Path,
    output_parquet_path: Path,
    registry_csv_path: Path | None,
    min_eligible: int,
    *,
    include_larynx: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], Counter[str]]:
    oar_specs = load_hnscc_pure_oar_specs(registry_csv_path)
    eligible: list[dict[str, Any]] = []
    excluded: dict[str, list[str]] = {}
    tally: Counter[str] = Counter()
    for idx in range(1, 201):
        cid = f"pt_{idx}"
        res, reasons = _process_single_case(
            train_pats_dir / cid, oar_specs, include_larynx=include_larynx
        )
        if res is None:
            excluded[cid] = reasons
            tally.update(reasons)
        else:
            eligible.append(res)
    sha = _write_processed_parquet(eligible, output_parquet_path)
    base: dict[str, Any] = {
        "n_eligible": len(eligible),
        "n_excluded": len(excluded),
        "min_eligible_required": min_eligible,
        "eligible_case_ids": [c["case_id"] for c in eligible],
        "excluded_cases": excluded,
        "processed_artifact_path": output_parquet_path.as_posix(),
        "processed_artifact_sha256": sha,
    }
    return eligible, base, tally


def _summarize_3oar_s_std(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {"n_cases": 0, "overall_feasible_pct": 0.0, "oars": {}}
    per_oar: dict[str, dict[str, float]] = {}
    for oid in ("spinal_cord", "brainstem", "parotid_contralateral"):
        ntcps = np.array([c["oars"][oid]["s_std_ntcp"] for c in cases], dtype=np.float64)
        d003 = np.array([c["oars"][oid]["d003cc_s_std_eqd2_gy"] for c in cases], dtype=np.float64)
        feas = np.array([float(c["oars"][oid]["s_std_feasible"]) for c in cases], dtype=np.float64)
        per_oar[oid] = {
            "ntcp_median": float(np.median(ntcps)),
            "ntcp_iqr": float(np.percentile(ntcps, 75) - np.percentile(ntcps, 25)),
            "d003cc_eqd2_median_gy": float(np.median(d003)),
            "feasible_pct": float(100.0 * np.mean(feas)),
        }
    overall_pct = float(100.0 * np.mean([float(c["s_std_all_oars_feasible"]) for c in cases]))
    return {"n_cases": len(cases), "overall_feasible_pct": overall_pct, "oars": per_oar}


def audit_openkbp_cohort(
    train_pats_dir: Path,
    output_parquet_path: Path,
    *,
    registry_csv_path: Path | None = None,
    min_eligible: int = 78,
) -> dict[str, Any]:
    """Audit pt_1..pt_200 without imputation, extract 4-OAR DVHs, and emit Gate 10 summary."""
    eligible, base, tally = _scan_and_write(
        train_pats_dir, output_parquet_path, registry_csv_path, min_eligible, include_larynx=True
    )
    return {
        "total_training_cases_inspected": 200,
        "gate10_pass": len(eligible) >= min_eligible,
        "exclusion_reason_tally": dict(sorted(tally.items())),
        "baseline_S_std_summary": summarize_baseline_s_std(eligible),
        **base,
    }


def build_phase5_3oar_sensitivity_cohort(
    train_pats_dir: Path,
    output_parquet_path: Path,
    *,
    primary_eligible_case_ids: Sequence[str] | None = None,
    registry_csv_path: Path | None = None,
    min_eligible: int = 167,
) -> dict[str, Any]:
    """Build isolated non-pooled Phase 5 3-OAR sensitivity Parquet (Larynx omitted)."""
    eligible, base, tally = _scan_and_write(
        train_pats_dir, output_parquet_path, registry_csv_path, min_eligible, include_larynx=False
    )
    tbl = pq.read_table(str(output_parquet_path), columns=["oars_json"])
    if any("larynx" in json.loads(raw_json) for raw_json in tbl["oars_json"].to_pylist()):
        raise AssertionError("larynx unexpectedly present in Phase 5 3-OAR sensitivity Parquet")

    sens_ids: list[str] = base["eligible_case_ids"]
    is_subset = (
        primary_eligible_case_ids is None
        or set(primary_eligible_case_ids).issubset(sens_ids)
    )
    assert is_subset, "Primary 4-OAR cases must be a strict subset of Phase 5 3-OAR cohort"

    return {
        "sensitivity_gate_pass": len(eligible) >= min_eligible,
        "exclusion_tallies": dict(sorted(tally.items())),
        "primary_is_strict_subset": is_subset,
        "baseline_s_std_3oar_feasibility_summary": _summarize_3oar_s_std(eligible),
        **base,
    }


def ingest_openkbp_cohort(
    train_pats_dir: Path,
    output_parquet_path: Path,
    *,
    registry_csv_path: Path | None = None,
    min_eligible: int = 100,
) -> dict[str, Any]:
    """Ingest OpenKBP training cohort and hard-fail if N_eligible < min_eligible."""
    audit = audit_openkbp_cohort(
        train_pats_dir, output_parquet_path,
        registry_csv_path=registry_csv_path, min_eligible=min_eligible,
    )
    if not audit["gate10_pass"]:
        raise ValueError(
            f"Gate 10 hard failure: n_eligible={audit['n_eligible']} < N_min={min_eligible}"
        )
    return audit
