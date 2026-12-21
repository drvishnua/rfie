"""Exploratory Option B: 6th 'R' — Immune Preservation (EDIC) & cGAS-STING/Trex1 Audit.

References:
- Jin et al., Cancers 2021;13(24):6193 (doi:10.3390/cancers13246193)
- Xu et al., Radiother Oncol 2020;146:180-186 (doi:10.1016/j.radonc.2020.02.015)
- Vanpouille-Box et al., Nat Commun 2017;8(1):15618 (doi:10.1038/ncomms15618)

Zero fabricated immune-kill TCP equations; strictly descriptive exposure metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EDIC_TAG = "INTEGRAL_BODY_DOSE_PARAMETRIC_SENSITIVITY_NO_WHOLE_BODY_CT"
G4_LYMPHOPENIA_THRESHOLD_GY: float = 4.0
DEFAULT_NSCLC_MBD_STD_GY: tuple[float, float, float] = (2.5, 4.0, 5.5)


@dataclass(frozen=True)
class ImmuneAuditResult:
    """Circulating-blood exposure, thoracic EDIC sensitivity, and Trex1 window flags."""

    f_blood_n: float
    r_blood_vs_std: float
    edic_low_gy: float | None
    edic_mid_gy: float | None
    edic_high_gy: float | None
    mld_gy: float | None
    mhd_gy: float | None
    margin_to_4gy_mid_gy: float | None
    n_fx_immunogenic_6_10gy: int
    dose_frac_immunogenic_6_10gy: float
    n_fx_above_trex1_12gy: int
    max_dose_gy: float
    immunogenic_window: str


def blood_fraction_factor(n_fx: int) -> float:
    """Universal small-vessel circulating-blood factor (Jin et al., Cancers 2021)."""
    if n_fx <= 0:
        return 0.0
    return 0.45 + 0.35 * 0.85 * math.sqrt(float(n_fx) / 45.0)


def classify_immunogenic_window(d_gy: np.ndarray) -> tuple[int, float, int, float, str]:
    """Classify cGAS-STING vs Trex1 dose window (Vanpouille-Box et al., Nat Commun 2017)."""
    d = np.asarray(d_gy, dtype=np.float64)
    d = d[d > 0.0]
    if d.size == 0:
        return 0, 0.0, 0, 0.0, "SUB_THRESHOLD_LT_6GY"
    d_tot = float(np.sum(d))
    max_d = float(np.max(d))
    mask_imm = (d >= 6.0 - 1e-9) & (d <= 10.0 + 1e-9)
    n_imm = int(np.sum(mask_imm))
    frac_imm = float(np.sum(d[mask_imm]) / max(d_tot, 1e-12))
    n_gt12 = int(np.sum(d > 12.0 + 1e-9))

    if n_gt12 > 0 or max_d > 12.0 + 1e-9:
        flag = "TREX1_SUPPRESSION_RISK_GT_12GY"
    elif max_d > 10.0 + 1e-9:
        flag = "TRANSITION_10_12GY"
    elif n_imm > 0:
        flag = "IMMUNOGENIC_PRIMING_WINDOW_6_10GY"
    else:
        flag = "SUB_THRESHOLD_LT_6GY"
    return n_imm, frac_imm, n_gt12, max_d, flag


def compute_thoracic_edic(
    n_fx: int,
    total_dose_gy: float,
    mean_s_lung: float,
    mean_s_pericardium: float,
    *,
    mbd_std_band_gy: tuple[float, float, float] = DEFAULT_NSCLC_MBD_STD_GY,
    std_total_dose_gy: float = 60.0,
) -> tuple[float, float, float, float, float]:
    """Compute NSCLC EDIC across parametric MBD sensitivity band (low, mid, high, MLD, MHD)."""
    f_b = blood_fraction_factor(n_fx)
    mld = float(mean_s_lung) * float(total_dose_gy)
    mhd = float(mean_s_pericardium) * float(total_dose_gy)
    scale = float(total_dose_gy) / max(float(std_total_dose_gy), 1e-12)
    ed_lo = 0.12 * mld + 0.08 * mhd + f_b * (mbd_std_band_gy[0] * scale)
    ed_mid = 0.12 * mld + 0.08 * mhd + f_b * (mbd_std_band_gy[1] * scale)
    ed_hi = 0.12 * mld + 0.08 * mhd + f_b * (mbd_std_band_gy[2] * scale)
    return ed_lo, ed_mid, ed_hi, mld, mhd


def evaluate_immune_audit(
    d_gy: np.ndarray,
    *,
    n_std: int,
    d_std_gy: float,
    mean_s_lung: float | None = None,
    mean_s_pericardium: float | None = None,
) -> ImmuneAuditResult:
    """Compute complete circulating-blood, EDIC (if thoracic DVHs provided), and Trex1 audit."""
    d = np.asarray(d_gy, dtype=np.float64)
    d = d[d > 0.0]
    n_fx = int(d.size)
    d_tot = float(np.sum(d))
    f_b = blood_fraction_factor(n_fx)
    f_std = blood_fraction_factor(n_std)
    r_blood = (f_b * d_tot) / max(f_std * d_std_gy, 1e-12)

    ed_lo = ed_mid = ed_hi = mld = mhd = margin = None
    if mean_s_lung is not None and mean_s_pericardium is not None:
        ed_lo, ed_mid, ed_hi, mld, mhd = compute_thoracic_edic(
            n_fx, d_tot, mean_s_lung, mean_s_pericardium
        )
        margin = G4_LYMPHOPENIA_THRESHOLD_GY - ed_mid

    n_imm, frac_imm, n_gt12, max_d, flag = classify_immunogenic_window(d)
    return ImmuneAuditResult(
        f_blood_n=f_b,
        r_blood_vs_std=r_blood,
        edic_low_gy=ed_lo,
        edic_mid_gy=ed_mid,
        edic_high_gy=ed_hi,
        mld_gy=mld,
        mhd_gy=mhd,
        margin_to_4gy_mid_gy=margin,
        n_fx_immunogenic_6_10gy=n_imm,
        dose_frac_immunogenic_6_10gy=frac_imm,
        n_fx_above_trex1_12gy=n_gt12,
        max_dose_gy=max_d,
        immunogenic_window=flag,
    )
