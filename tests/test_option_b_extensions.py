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
    """Equilibrium multipliers average to 1.0 and 24h anchor yields exact zero differential."""
    eq_mean = sum(p * m for p, m in zip(EQ_PHASES, PHASE_MULT, strict=True))
    assert abs(eq_mean - 1.0) < 1e-12

    d = np.array([2.0] * 10, dtype=np.float64)
    dr = np.full(10, 60.0, dtype=np.float64)
    t = np.array([i * (24.0 + 2.0 / 60.0) for i in range(10)], dtype=np.float64)
    res = simulate_cell_cycle_sync(d, t, dr, alpha=0.35, beta=0.035, b_arrest=1.8)
    assert abs(res.delta_log_kill_vs_24h) < 1e-12
    assert abs(res.tcp_eot_sync - res.tcp_eot_eq_lq) < 1e-12
    assert abs(res.delta_log10_sf) < 1e-12


def test_g2m_synchronization_peak_in_8_to_16h() -> None:
    """3-compartment G2/M block peaks at 8-12 h (< 0.40) and b=0 is monotone resensitizing."""
    dr = np.array([60.0, 60.0], dtype=np.float64)
    d = np.array([2.5, 2.5], dtype=np.float64)
    for b_tier in (0.8, 1.8, 3.5):
        kills: dict[float, float] = {}
        for gap_h in (4.0, 8.0, 12.0, 16.0, 24.0):
            t = np.array([0.0, d[0] / dr[0] + gap_h], dtype=np.float64)
            res = simulate_cell_cycle_sync(
                d, t, dr, alpha=0.35, beta=0.035, t_cycle_h=24.0, b_arrest=b_tier
            )
            assert res.peak_g2m_fraction < 0.40
            kills[gap_h] = res.delta_log_kill_vs_24h
        assert abs(kills[24.0]) < 1e-12
        assert max(kills[8.0], kills[12.0]) > kills[4.0]
        assert max(kills[8.0], kills[12.0]) > kills[24.0]

    # b_arrest = 0.0 matches Brenner-like monotonic resensitization (4 h < 24 h)
    t4 = np.array([0.0, d[0] / dr[0] + 4.0], dtype=np.float64)
    t24 = np.array([0.0, d[0] / dr[0] + 24.0], dtype=np.float64)
    r4 = simulate_cell_cycle_sync(d, t4, dr, alpha=0.35, beta=0.035, b_arrest=0.0)
    r24 = simulate_cell_cycle_sync(d, t24, dr, alpha=0.35, beta=0.035, b_arrest=0.0)
    assert r4.log_kill_3comp < r24.log_kill_3comp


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
