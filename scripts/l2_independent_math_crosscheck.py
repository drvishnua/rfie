"""Zero-rfie-import math cross-check (math + json + pandas ONLY) on 2 PortPy NSCLC plans."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _lkb_eqd2_and_ntcp(
    s_vals: list[float], v_vals: list[float], n_fx: int, d_fx: float,
    td50: float, m_val: float, n_val: float, rho_o: float,
) -> float:
    d_tot = n_fx * d_fx
    q_eff = n_fx * d_fx * d_fx
    eqd2_sum = 0.0
    for s_k, v_k in zip(s_vals, v_vals, strict=True):
        bed_k = s_k * d_tot + (s_k * s_k * q_eff) / rho_o
        eqd2_k = bed_k / (1.0 + 2.0 / rho_o)
        eqd2_sum += v_k * (max(eqd2_k, 0.0) ** (1.0 / n_val))
    eud = eqd2_sum ** n_val
    return _norm_cdf((eud - td50) / (m_val * td50))


def _jin_edic_itdv(
    n_fx: int, d_tot: float, mld_r: float, mhd_r: float, mbd_r: float, bvol_cc: float
) -> float:
    f_b = 0.45 + 0.35 * 0.85 * math.sqrt(n_fx / 45.0)
    return 0.12 * (mld_r * d_tot) + 0.08 * (mhd_r * d_tot) + f_b * (mbd_r * d_tot * bvol_cc / 61800.0)  # noqa: E501


def main() -> int:
    df = pd.read_parquet(Path("data/processed/level2/portpy_nsclc_20bin_dvhs.parquet"))
    reg = pd.read_csv(Path("manifests/clinical_ntcp_registry.csv"))
    sp = reg[(reg["site_id"] == "NSCLC") & (reg["organ_id"] == "normal_lungs")].iloc[0]
    td50, m_v, n_v, rho_o = float(sp["TD50_Gy"]), float(sp["m_val"]), float(sp["n_val"]), float(sp["alpha_beta_Gy"])  # noqa: E501

    pats = sorted(df["patient_id"].unique().tolist())[:2]
    results = []
    for pat in pats:
        row = df[(df["patient_id"] == pat) & (df["organ_id"] == "normal_lungs")].iloc[0]
        nt_ind = _lkb_eqd2_and_ntcp(list(row["s_Ok"]), list(row["v_Ok"]), 30, 2.0, td50, m_v, n_v, rho_o)  # noqa: E501
        ed_ind = _jin_edic_itdv(
            30, 60.0, float(row["mean_lung_dose_ratio"]), float(row["mean_heart_dose_ratio"]),
            float(row["mean_body_dose_ratio"]), float(row["body_volume_cc"]),
        )
        results.append({
            "patient_id": pat, "independent_lung_ntcp_30x2": round(nt_ind, 8),
            "independent_edic_itdv_30x2_gy": round(ed_ind, 8),
        })
    print(json.dumps({"crosscheck_patients": results, "imports": ["math", "json", "pandas"]}, indent=2))  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
