"""Deterministic unit tests for Option B (OSF_Deviation_003) extensions."""

from __future__ import annotations

import csv
import math

import numpy as np

from rfie.config import MANIFEST_DIR
from rfie.physics.cell_cycle_extension import (
    EQ_PHASES,
    PHASE_MULT,
    compute_brenner_resensitization,
    simulate_cell_cycle_sync,
)
from rfie.physics.immune_extension import (
    blood_fraction_factor,
    classify_immunogenic_window,
    compute_thoracic_edic,
)


def test_cell_cycle_equilibrium_exact_lq_recovery() -> None:
    """When arrest a_max=0, 3-phase ODE recovers equilibrium LQ within 1e-12."""
    eq_mean = sum(p * m for p, m in zip(EQ_PHASES, PHASE_MULT, strict=True))
    assert abs(eq_mean - 1.0) < 1e-12

    d = np.array([2.0] * 10, dtype=np.float64)
    t = np.array([i * 24.0 for i in range(10)], dtype=np.float64)
    dr = np.full(10, 60.0, dtype=np.float64)
    res = simulate_cell_cycle_sync(d, t, dr, alpha=0.35, beta=0.035, a_max=0.0)
    assert abs(res.log_sf_sync - res.log_sf_eq_lq) < 1e-12
    assert abs(res.tcp_eot_sync - res.tcp_eot_eq_lq) < 1e-12
    assert abs(res.delta_log10_sf) < 1e-12


def test_g2m_synchronization_peak_in_8_to_16h() -> None:
    """Under G2/M checkpoint arrest, 8-16 h priming-boost gaps yield stronger G2/M peak."""
    dr = np.array([60.0, 60.0], dtype=np.float64)
    d = np.array([2.0, 2.0], dtype=np.float64)
    peaks: dict[float, float] = {}
    for gap_h in (4.0, 8.0, 12.0, 16.0, 24.0):
        t = np.array([0.0, d[0] / dr[0] + gap_h], dtype=np.float64)
        res = simulate_cell_cycle_sync(
            d, t, dr, alpha=0.35, beta=0.035, t_peak_arrest_h=12.0, t_cycle_h=24.0, a_max=0.45
        )
        peaks[gap_h] = res.peak_g2m_fraction
    assert max(peaks[8.0], peaks[12.0], peaks[16.0]) > peaks[4.0]
    assert max(peaks[8.0], peaks[12.0], peaks[16.0]) >= peaks[24.0] - 1e-6


def test_brenner_resensitization_monotone_with_gap() -> None:
    """Brenner (1995) heterogeneity survival boost decreases monotonically as gap increases."""
    d = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    dr = np.full(4, 60.0, dtype=np.float64)
    log_sfs = []
    for gap_h in (1.0, 6.0, 12.0, 24.0, 48.0):
        t = np.array([i * (d[0] / dr[0] + gap_h) for i in range(4)], dtype=np.float64)
        br = compute_brenner_resensitization(
            d, t, dr, alpha=0.35, beta=0.035, t_resens_h=12.0, sigma_alpha_rel=0.25
        )
        log_sfs.append(br.log_sf_brenner)
    assert all(log_sfs[i] >= log_sfs[i + 1] for i in range(len(log_sfs) - 1))


def test_jin_f_blood_and_edic_monotonicity() -> None:
    """Exact Jin et al. (2021) F_blood(45) == 0.7475 and EDIC drops monotonically with n."""
    assert math.isclose(blood_fraction_factor(45), 0.45 + 0.35 * 0.85, rel_tol=0.0, abs_tol=1e-12)
    ed45 = compute_thoracic_edic(45, 60.0, 0.28, 0.28)[1]
    ed30 = compute_thoracic_edic(30, 60.0, 0.28, 0.28)[1]
    ed20 = compute_thoracic_edic(20, 60.0, 0.28, 0.28)[1]
    ed7 = compute_thoracic_edic(7, 60.0, 0.28, 0.28)[1]
    assert ed45 > ed30 > ed20 > ed7


def test_vanpouille_box_immunogenic_window() -> None:
    """Exact Vanpouille-Box (2017) cGAS-STING/Trex1 dose-window classification."""
    assert classify_immunogenic_window(np.array([2.0, 2.0]))[4] == "SUB_THRESHOLD_LT_6GY"
    assert classify_immunogenic_window(np.array([8.0, 8.0]))[4] == "IMMUNOGENIC_PRIMING_WINDOW_6_10GY"  # noqa: E501
    assert classify_immunogenic_window(np.array([11.0, 11.0]))[4] == "TRANSITION_10_12GY"
    assert classify_immunogenic_window(np.array([15.0, 15.0]))[4] == "TREX1_SUPPRESSION_RISK_GT_12GY"  # noqa: E501


def test_validated_sources_zero_contradiction_with_priors() -> None:
    """Every overlapping parameter in validated_radiobiology_sources.csv matches frozen priors."""
    priors: dict[str, tuple[float, str]] = {}
    with (MANIFEST_DIR / "tumor_kinetics_priors.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            val = r["nominal_anchor_value"]
            if "/" not in val:
                priors[r["param_id"]] = (float(val), r["units"])

    val_path = MANIFEST_DIR / "option_b" / "validated_radiobiology_sources.csv"
    assert val_path.is_file()
    checked = 0
    with val_path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            pid = r["param_id"]
            if pid not in priors:
                continue
            p_val, p_unit = priors[pid]
            v_val = float(r["nominal_anchor_value"])
            if p_unit == "hours" and r["units"] == "days":
                v_val *= 24.0
            assert math.isclose(v_val, p_val, rel_tol=1e-9, abs_tol=1e-9), (
                f"Mismatch on {pid}: validated={v_val} vs prior={p_val}"
            )
            checked += 1
    assert checked >= 20
