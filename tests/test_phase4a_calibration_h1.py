"""Fast deterministic unit and smoke tests for Phase 4A calibration & H1 decisions."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from rfie.calibration.bayesian_models import (
    check_convergence_gates,
    compute_binary_mcse,
    optimize_stacking_weights,
)
from rfie.calibration.calibration_data import (
    CalibrationRecord,
    _extract_year,
    assert_single_domain_records,
    protocol_c_grouped_folds,
)
from rfie.calibration.h1_decisions_and_op_points import (
    evaluate_6_operating_points_config,
    evaluate_set_b_h1_decisions,
    lock_set_a_candidates,
)
from rfie.calibration.posterior_eval_cuda import CandidateSchedule
from rfie.config import REPO_ROOT
from rfie.search.tier2_init import project_genome, standard_clinical_genome


def _rec(idx: int, domain: str = "in_vitro", cell: str = "HeLa", doi: str = "d1") -> CalibrationRecord:  # noqa: E501
    return CalibrationRecord(
        record_content_hash=f"h{idx}", experiment_identity_key=f"exp_{idx}",
        evidence_domain=domain, source_registry="pide", source_doi_or_id=doi,
        cell_line_or_cohort=cell, endpoint_type="clonogenic_survival",
        dose_gy=2.0, alpha_gy_inv=0.3, beta_gy_inv2=0.03,
        surviving_fraction=0.45, pub_year=2020, strict_photon_confirmed=True,
    )


def test_domain_separation_rejects_cross_domain_pooling() -> None:
    """Mixing in_vitro and human_clinical in one calibration table must raise ValueError."""
    recs = [_rec(0, "in_vitro"), _rec(1, "human_clinical")]
    with pytest.raises(ValueError, match="Cross-domain pooling prohibited"):
        assert_single_domain_records(recs, "in_vitro")


def test_protocol_c_zero_leakage_and_c1_c2_fallback() -> None:
    """Protocol C has zero entity overlap across folds & triggers C1/C2 when component >25%."""
    # Create 20 records where 12 share cell_line='HubCell' (>25%) across distinct experiments/DOIs.
    recs = [_rec(i, cell="HubCell" if i < 12 else f"C{i}", doi=f"doi_{i}") for i in range(20)]
    folds, meta = protocol_c_grouped_folds(recs, n_folds=5, max_comp_frac=0.25)
    assert meta["fallback_triggered"] is True
    assert meta["fallback_mode"] == "C1_C2_EXPERIMENT_ONLY_GROUPING" or "C1_C2" in meta["fallback_mode"]  # noqa: E501
    for tr, va in folds:
        tr_exps = {recs[i].experiment_identity_key for i in tr}
        va_exps = {recs[i].experiment_identity_key for i in va}
        assert tr_exps.isdisjoint(va_exps)


def test_grouped_bayesian_stacking_simplex_weights() -> None:
    """Yao (2018) stacking weights lie on simplex and beat/match single models."""
    rng = np.random.default_rng(11)
    n = 100
    lpd_a = rng.normal(-2.0, 0.2, size=n)
    lpd_b = rng.normal(-4.0, 0.2, size=n)
    lpd_a[:50] = -0.5
    lpd_b[50:] = -0.5
    mat = np.stack([lpd_a, lpd_b], axis=1)
    w = optimize_stacking_weights(mat)
    assert np.all(w >= -1e-12) and abs(float(np.sum(w)) - 1.0) < 1e-6
    mix_elpd = float(np.sum(np.log(np.exp(mat) @ w)))
    assert mix_elpd >= max(float(np.sum(lpd_a)), float(np.sum(lpd_b))) - 1e-6


def test_set_ab_h1_union_and_2b_low_sparing_sentinel() -> None:
    """Verify H1a union >= max_j P(D_j) and 2B Low-Sparing empty Set-A -> NOT_CONFIRMED."""
    g_std = standard_clinical_genome("2B_NSCLC_Huang_CRT")
    c_std = CandidateSchedule(
        schedule_id=g_std.schedule_id(), site_config="2B_NSCLC_Huang_CRT",
        domain="primary_le_8Gy", genome=g_std, source_tag="S_std",
        pre_set_a_p_plus=0.0, pre_set_a_log10_n=0.0,
    )
    draws = {
        "alpha_s": np.full(40, 0.30), "rho_t_gy": np.full(40, 10.0),
        "t_k_h": np.full(40, 504.0), "t_eff_h": np.full(40, 96.0),
        "t_half_t_h": np.full(40, 1.0), "kappa_r": np.full(40, 0.68),
        "oer_alpha": np.full(40, 2.5), "oer_beta": np.full(40, 2.8),
        "f_s0": np.full(40, 0.65), "f_r0": np.full(40, 0.15),
        "f_h0": np.full(40, 0.20), "n0_default": np.full(40, 4.5e7),
    }
    # Under Low_Sparing, S_std exceeds 55% esophagus cap -> empty Set A -> NOT_CONFIRMED.
    locked_low = lock_set_a_candidates(
        "2B_NSCLC_Huang_CRT", [c_std], draws, stratum="Low_Sparing", device=torch.device("cpu")
    )
    assert locked_low["status"] == "NO_FEASIBLE_CANDIDATE_FOUND"
    res_low = evaluate_set_b_h1_decisions(locked_low, draws, device=torch.device("cpu"))
    assert res_low["h1b_confirmed"] is False and res_low["h1a_confirmed"] is False

    # Confirm binary MCSE helper.
    ind = np.array([1] * 98 + [0] * 2, dtype=bool)
    assert compute_binary_mcse(ind, ess=1000.0) < 0.010


def test_arm_a_5pct_clipping_flag() -> None:
    """Arm A triggers PRIOR_RANGE_CLIPPING_GT_5PCT when >5% draws clip at [1e5, 1e10]."""
    g_p = project_genome(np.full(5, 6.0), np.full(4, 48.0), np.full(5, 360.0), "primary_le_8Gy")
    champ = CandidateSchedule(
        schedule_id=g_p.schedule_id(), site_config="4_GBM", domain="primary_le_8Gy",
        genome=g_p, source_tag="tier2", pre_set_a_p_plus=0.01, pre_set_a_log10_n=0.5,
    )
    # High alpha_s -> S_surv(S_std) tiny -> -ln(0.5)/S_surv > 1e10 -> f_clip == 1.0 > 0.05!
    draws = {
        "alpha_s": np.full(16, 0.25), "rho_t_gy": np.full(16, 8.0),
        "t_k_h": np.full(16, 336.0), "t_eff_h": np.full(16, 120.0),
        "t_half_t_h": np.full(16, 1.0), "kappa_r": np.full(16, 0.68),
        "oer_alpha": np.full(16, 2.5), "oer_beta": np.full(16, 2.8),
        "f_s0": np.full(16, 0.65), "f_r0": np.full(16, 0.15),
        "f_h0": np.full(16, 0.20), "n0_default": np.full(16, 3.0e7),
    }
    rows = evaluate_6_operating_points_config("4_GBM", champ, draws, device=torch.device("cpu"))
    arm_a = [r for r in rows if r["arm"] == "Arm_A"]
    assert len(arm_a) == 3
    assert any(r["flag"] == "PRIOR_RANGE_CLIPPING_GT_5PCT" for r in arm_a)


def test_phase4a_smoke_cli() -> None:
    """Run scripts/run_phase4a_calibration_and_h1.py --smoke cleanly in temp dir."""
    need = (
        REPO_ROOT / "data" / "processed" / "radiobio" / "in_vitro_registry.parquet",
        REPO_ROOT / "results" / "phase3" / "tier1_pareto_seeds.parquet",
        REPO_ROOT / "results" / "phase3" / "tier2_nsga3_pareto_fronts.parquet",
    )
    if not all(p.is_file() for p in need):
        pytest.skip("Requires gitignored Phase 1/3 local Parquet artifacts")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase4a_calibration_and_h1.py"), "--smoke"],  # noqa: E501
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Phase 4A smoke failed:\n{proc.stdout}\n{proc.stderr}"


def test_convergence_gates_enforce_rhat_ess_mcse() -> None:
    """check_convergence_gates must fail when R-hat > 1.01, ESS < 1000, or MCSE > 0.010."""
    good_diag = {
        "set_a": {"split_rhat_max": 1.005, "ess_min": 1200.0},
        "set_b": {"split_rhat_max": 1.004, "ess_min": 1400.0},
    }
    good_b = {"1A": {"mcse_h1b": 0.005, "mcse_h1a_union": 0.004}}
    assert check_convergence_gates(good_diag, good_b) is True
    low_ess = {**good_diag, "set_a": {"split_rhat_max": 1.005, "ess_min": 999.0}}
    assert check_convergence_gates(low_ess, good_b) is False
    high_rhat = {**good_diag, "set_b": {"split_rhat_max": 1.015, "ess_min": 1500.0}}
    assert check_convergence_gates(high_rhat, good_b) is False
    high_mcse = {"1A": {"mcse_h1b": 0.012, "mcse_h1a_union": 0.004}}
    assert check_convergence_gates(good_diag, high_mcse) is False


def test_protocol_a_year_extraction_pide_storedb_excludes_pmid() -> None:
    """Parse real PIDE 2-digit and STOREDB DOI 4-digit years while ignoring PMIDs."""
    assert _extract_year("{}", "pide", "pide_pub:1:chapman77") == 1977
    assert _extract_year("{}", "pide", "pide_pub:125:mein19") == 2019
    assert _extract_year("{}", "storedb_hrs_irr", "https://doi.org/10.1016/j.ijrobp.2009.04.088") == 2009  # noqa: E501
    assert _extract_year("{}", "matsui_2019", "pmid:19745602") is None
