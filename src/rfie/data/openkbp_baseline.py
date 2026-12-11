"""Baseline S_std (70 Gy / 35 fx) LKB NTCP and cohort summary helpers for OpenKBP Gate 10."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from rfie.config import MANIFEST_DIR

S_STD_FRACTIONS: int = 35
S_STD_DOSE_PER_FX_GY: float = 2.0
S_STD_TOTAL_DOSE_GY: float = S_STD_FRACTIONS * S_STD_DOSE_PER_FX_GY


@dataclass(frozen=True, slots=True)
class HnsccOarSpec:
    """Frozen MLE LKB specification for one HNSCC OAR from clinical_ntcp_registry.csv."""

    organ_id: str
    td50_gy: float
    m_val: float
    n_val: float
    rho_gy: float
    tau: float
    d003cc_limit_gy: float | None = None


def load_hnscc_pure_oar_specs(
    registry_csv: Path | None = None,
) -> dict[str, HnsccOarSpec]:
    """Load the 4 HNSCC Pure OpenKBP OAR LKB specs from clinical_ntcp_registry.csv."""
    csv_path = registry_csv or (MANIFEST_DIR / "clinical_ntcp_registry.csv")
    limits: dict[str, float | None] = {
        "spinal_cord": 50.0,
        "brainstem": 54.0,
        "parotid_contralateral": None,
        "larynx": None,
    }
    specs: dict[str, HnsccOarSpec] = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["site_id"] != "HNSCC":
                continue
            oid = row["organ_id"]
            if oid not in limits:
                continue
            specs[oid] = HnsccOarSpec(
                organ_id=oid,
                td50_gy=float(row["TD50_Gy"]),
                m_val=float(row["m_val"]),
                n_val=float(row["n_val"]),
                rho_gy=float(row["alpha_beta_Gy"]),
                tau=float(row["hard_feasibility_threshold_tau"]),
                d003cc_limit_gy=limits[oid],
            )
    if set(specs) != set(limits):
        raise ValueError(f"Missing HNSCC OAR specs in {csv_path}: {set(limits) - set(specs)}")
    return specs


def eval_s_std_lkb_ntcp(
    s_bins: Sequence[float],
    v_bins: Sequence[float],
    spec: HnsccOarSpec,
) -> tuple[float, float]:
    """Evaluate baseline S_std (70 Gy / 35 fx): per-bin BED -> EQD2 -> gEUD -> LKB NTCP."""
    s_arr = np.asarray(s_bins, dtype=np.float64)
    v_arr = np.asarray(v_bins, dtype=np.float64)
    d_ref = S_STD_TOTAL_DOSE_GY
    q_ref = float(S_STD_FRACTIONS) * (S_STD_DOSE_PER_FX_GY**2)
    bed_bins = s_arr * d_ref + (s_arr**2) * (q_ref / spec.rho_gy)
    eqd2_bins = bed_bins / (1.0 + 2.0 / spec.rho_gy)
    geud = float(
        np.power(
            np.sum(v_arr * np.power(np.maximum(0.0, eqd2_bins), 1.0 / spec.n_val)),
            spec.n_val,
        )
    )
    z = (geud - spec.td50_gy) / (spec.m_val * spec.td50_gy)
    return float(stats.norm.cdf(z)), geud


def eval_s_std_d003cc_eqd2(s_003cc: float, rho_gy: float) -> float:
    """Convert raw D0.03cc sparing ratio to EQD2 (Gy) under S_std (70 Gy / 35 fx)."""
    bed = s_003cc * S_STD_TOTAL_DOSE_GY + (s_003cc**2) * (
        float(S_STD_FRACTIONS) * (S_STD_DOSE_PER_FX_GY**2) / rho_gy
    )
    return float(bed / (1.0 + 2.0 / rho_gy))


def summarize_baseline_s_std(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize baseline S_std NTCP, D0.03cc EQD2, and feasibility rates per OAR."""
    if not cases:
        return {"n_cases": 0, "overall_feasible_pct": 0.0, "oars": {}}
    overall_pct = float(np.mean([c["s_std_all_oars_feasible"] for c in cases])) * 100.0
    oar_summary: dict[str, Any] = {}
    for oid in ("spinal_cord", "brainstem", "parotid_contralateral", "larynx"):
        ntcps: NDArray[np.float64] = np.array(
            [c["oars"][oid]["s_std_ntcp"] for c in cases], dtype=np.float64
        )
        d003s: NDArray[np.float64] = np.array(
            [c["oars"][oid]["d003cc_s_std_eqd2_gy"] for c in cases], dtype=np.float64
        )
        feas = float(np.mean([c["oars"][oid]["s_std_feasible"] for c in cases])) * 100.0
        q_n = np.quantile(ntcps, [0.0, 0.25, 0.5, 0.75, 1.0])
        q_d = np.quantile(d003s, [0.0, 0.25, 0.5, 0.75, 1.0])
        oar_summary[oid] = {
            "feasible_pct": round(feas, 2),
            "ntcp_min_q25_median_q75_max": [round(float(x), 6) for x in q_n],
            "d003cc_eqd2_min_q25_median_q75_max_gy": [round(float(x), 3) for x in q_d],
        }
    return {
        "n_cases": len(cases),
        "overall_feasible_pct": round(overall_pct, 2),
        "oars": oar_summary,
    }
