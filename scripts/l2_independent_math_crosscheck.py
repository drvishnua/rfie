"""Zero-rfie-import finite-pulse Markov Lea-Catcheside + LKB + Jin EDIC cross-check.

Uses ONLY stdlib (json, math, pathlib) and pandas — zero imports from rfie or torch.
Verifies contiguous-pulse collapse (< 1e-10) and prints exact NTCP / EDIC values for
5 real PortPy NSCLC patients under both uniform S_std (30x2 Gy) and the non-uniform
2A track_a_max_control schedule (29 fx / 61.12 Gy).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _phi_safe(x: float) -> float:
    if abs(x) < 1e-3:
        return 1.0 - x / 2.0 + x**2 / 6.0 - x**3 / 24.0 + x**4 / 120.0 - x**5 / 720.0
    return -math.expm1(-x) / x


def _g_safe(x: float) -> float:
    if abs(x) < 0.05:
        return (
            1.0 - x / 3.0 + x**2 / 12.0 - x**3 / 60.0 + x**4 / 360.0
            - x**5 / 2520.0 + x**6 / 20160.0 - x**7 / 181440.0
        )
    return 2.0 * (x + math.expm1(-x)) / (x * x)


def markov_repair_q(
    doses: list[float], starts_h: list[float], dose_rates_gy_h: list[float], t_half_h: float
) -> float:
    """Exact O(n) finite-pulse Markovian Lea-Catcheside Q_eff (Gy^2)."""
    mu = math.log(2.0) / t_half_h
    m_prev = 0.0
    t_prev_end = 0.0
    has_active = False
    q_tot = 0.0
    for di, ti, dr_i in zip(doses, starts_h, dose_rates_gy_h, strict=True):
        if di <= 0.0:
            continue
        tau_i = di / dr_i
        raw_gap = max(ti - t_prev_end, 0.0) if has_active else 0.0
        m_minus = m_prev * math.exp(-mu * raw_gap)
        x_i = mu * tau_i
        phi_i = _phi_safe(x_i)
        g_i = _g_safe(x_i)
        q_tot += g_i * (di * di) + 2.0 * di * phi_i * m_minus
        m_prev = m_minus * math.exp(-x_i) + di * phi_i
        t_prev_end = ti + tau_i
        has_active = True
    return q_tot


def lkb_ntcp_from_qeff(
    s_vals: list[float], v_vals: list[float], d_tot: float, q_eff: float,
    td50: float, m_val: float, n_val: float, rho_o: float,
) -> float:
    """Exact bin-level BED -> EQD2 -> gEUD -> LKB NTCP."""
    eqd2_sum = 0.0
    for s_k, v_k in zip(s_vals, v_vals, strict=True):
        bed_k = s_k * d_tot + (s_k * s_k * q_eff) / rho_o
        eqd2_k = bed_k / (1.0 + 2.0 / rho_o)
        eqd2_sum += v_k * (max(eqd2_k, 0.0) ** (1.0 / n_val))
    eud = eqd2_sum ** n_val
    return _norm_cdf((eud - td50) / (m_val * td50))


def jin_edic_itdv(
    n_fx: int, d_tot: float, mld_r: float, mhd_r: float, mbd_r: float, bvol_cc: float
) -> float:
    """CT-grounded Jin et al. EDIC_itdv formula (Gy)."""
    f_b = 0.45 + 0.35 * 0.85 * math.sqrt(n_fx / 45.0)
    return 0.12 * (mld_r * d_tot) + 0.08 * (mhd_r * d_tot) + f_b * (mbd_r * d_tot * bvol_cc / 61800.0)  # noqa: E501


def _verify_contiguous_pulse_collapse() -> float:
    dr = 360.0
    q_split = markov_repair_q([2.0, 2.0], [0.0, 2.0 / dr], [dr, dr], t_half_h=1.5)
    q_single = markov_repair_q([4.0], [0.0], [dr], t_half_h=1.5)
    diff = abs(q_split - q_single)
    if diff >= 1e-10:
        raise AssertionError(f"Contiguous-pulse collapse failed: {diff}")
    return diff


def main() -> int:
    collapse_diff = _verify_contiguous_pulse_collapse()
    df = pd.read_parquet(Path("data/processed/level2/portpy_nsclc_20bin_dvhs.parquet"))
    reg = pd.read_csv(Path("manifests/clinical_ntcp_registry.csv"))
    lkb_rows = reg[(reg["site_id"] == "NSCLC") & (reg["model_family"] == "LKB")]
    specs = {
        str(r["organ_id"]): (
            float(r["TD50_Gy"]), float(r["m_val"]), float(r["n_val"]),
            float(r["alpha_beta_Gy"]), float(r["T_half_O_med_h"]),
        )
        for _, r in lkb_rows.iterrows()
    }
    p3 = json.loads(Path("results/level2/l2_phase3_search_summary.json").read_text(encoding="utf-8"))  # noqa: E501
    ch = p3["configs"]["2A_NSCLC_Belderbos_RT"]["candidate_roles"]["track_a_max_control"]
    d_mod = [float(x) for x in ch["doses"]]
    t_mod = [float(x) for x in ch["starts_h"]]
    dr_mod = [float(ch.get("dose_rate_gy_h", 360.0))] * len(d_mod)
    d_std = [2.0] * 30
    t_std = [float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(30)]
    dr_std = [360.0] * 30

    pats = sorted(df["patient_id"].unique().tolist())[:5]
    out_pats = []
    for pat in pats:
        pdf = df[df["patient_id"] == pat]
        entry: dict[str, object] = {"patient_id": pat, "oars": {}}
        oars_d: dict[str, dict[str, float]] = {}
        for oid, (td50, m_v, n_v, rho_o, t_half) in sorted(specs.items()):
            sub = pdf[pdf["organ_id"] == oid]
            if sub.empty:
                continue
            row = sub.iloc[0]
            s_v, v_v = list(row["s_Ok"]), list(row["v_Ok"])
            q_std = markov_repair_q(d_std, t_std, dr_std, t_half)
            q_mod = markov_repair_q(d_mod, t_mod, dr_mod, t_half)
            nt_std = lkb_ntcp_from_qeff(s_v, v_v, sum(d_std), q_std, td50, m_v, n_v, rho_o)
            nt_mod = lkb_ntcp_from_qeff(s_v, v_v, sum(d_mod), q_mod, td50, m_v, n_v, rho_o)
            oars_d[oid] = {
                "ntcp_s_std": round(nt_std, 10),
                "ntcp_2a_max_control": round(nt_mod, 10),
            }
            if oid == "normal_lungs":
                entry["edic_s_std_gy"] = round(jin_edic_itdv(
                    len(d_std), sum(d_std), float(row["mean_lung_dose_ratio"]),
                    float(row["mean_heart_dose_ratio"]), float(row["mean_body_dose_ratio"]),
                    float(row["body_volume_cc"]),
                ), 10)
                entry["edic_2a_max_control_gy"] = round(jin_edic_itdv(
                    len(d_mod), sum(d_mod), float(row["mean_lung_dose_ratio"]),
                    float(row["mean_heart_dose_ratio"]), float(row["mean_body_dose_ratio"]),
                    float(row["body_volume_cc"]),
                ), 10)
        entry["oars"] = oars_d
        out_pats.append(entry)

    print(json.dumps({
        "imports": ["json", "math", "pathlib", "pandas"],
        "contiguous_pulse_collapse_abs_diff": collapse_diff,
        "schedule_2a_max_control": {"n_fx": len(d_mod), "total_dose_gy": round(sum(d_mod), 4)},
        "crosscheck_patients": out_pats,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
