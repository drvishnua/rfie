"""Adversarial hardening unit tests for Level 2 Phase 2B."""

from __future__ import annotations

import math

import numpy as np
import torch

from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_mpc_engine import (
    build_l2_virtual_cohort,
    check_l2_edic_ceiling,
    run_l2_mpc_simulation,
)
from rfie.level2.l2_search_track_a_b import run_l2_track_nsga3
from rfie.simulation.mpc_virtual_patients import PairedVirtualCohort


def test_zero_oracle_leakage_perturbing_hidden_n0() -> None:
    """Perturbing hidden patient n0_true with fixed noisy obs gives IDENTICAL MPC actions."""
    dev = torch.device("cpu")
    coh = load_l2_cohort("3_PROSTATE", dev)
    # Pad draws to 5 cols expected by bayesian_models
    draws5 = np.zeros((32, 5), dtype=np.float64)
    draws5[:, 0], draws5[:, 1] = np.log(0.15), np.log(0.08)

    vp1 = build_l2_virtual_cohort(coh, draws5, v_patients=4, seed=123)
    kin2 = {k: v.copy() for k, v in vp1.kinetics.items()}
    kin2["n0_default"] = kin2["n0_default"] * 100.0  # Massive hidden n0 perturbation!
    vp2 = PairedVirtualCohort(
        config_id=vp1.config_id, site_id=vp1.site_id, v_patients=vp1.v_patients,
        strata_n=vp1.strata_n, stratum_idx=vp1.stratum_idx, case_idx=vp1.case_idx,
        kinetics=kin2, organ_specs=vp1.organ_specs, inner_re=vp1.inner_re,
        z_tox_indep=vp1.z_tox_indep, u_tox=vp1.u_tox,
        obs_noise_v_log=vp1.obs_noise_v_log, obs_noise_h_logit=vp1.obs_noise_h_logit,
        mask_v=vp1.mask_v, mask_h=vp1.mask_h,
    )
    ol = {
        "doses": [2.0] * 39,
        "starts_h": [float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(39)],
        "dose_rate_gy_h": 360.0,
    }
    fixed_v = np.full((4,), 25.0, dtype=np.float64)
    fixed_h = np.full((4,), 0.20, dtype=np.float64)
    t1 = run_l2_mpc_simulation(coh, vp1, ol, draws5, n_particles=16, seed=77, device=dev, fixed_obs_override=(fixed_v, fixed_h))  # noqa: E501
    t2 = run_l2_mpc_simulation(coh, vp2, ol, draws5, n_particles=16, seed=77, device=dev, fixed_obs_override=(fixed_v, fixed_h))  # noqa: E501
    assert np.array_equal(t1.sim.d_delivered_mpc, t2.sim.d_delivered_mpc)
    assert np.array_equal(t1.sim.t_delivered_mpc, t2.sim.t_delivered_mpc)
    assert t1.action_counts == t2.action_counts


def test_live_edic_ceiling_blocks_unsafe_escalation() -> None:
    """Adaptive EDIC guard rejects escalating plan crossing 4.0 Gy when baseline <= 4.0 Gy."""
    ok_safe, ed_s, ceil_s = check_l2_edic_ceiling(30, 60.0, 0.14, 0.03, 0.06, 30000.0, edic_std=3.0)
    assert ok_safe and math.isclose(ceil_s, 4.0, abs_tol=1e-12) and ed_s <= 4.0
    ok_bad, ed_b, _ = check_l2_edic_ceiling(45, 78.0, 0.20, 0.08, 0.10, 45000.0, edic_std=3.0)
    assert not ok_bad and ed_b > 4.0

    # Regression: residual_guard_breach_rate comes from tel_w & EDIC never mutates sc_ok
    from rfie.config import REPO_ROOT

    eng_src = (REPO_ROOT / "src" / "rfie" / "level2" / "l2_mpc_engine.py").read_text(encoding="utf-8")  # noqa: E501
    assert 'tel_w.get("residual_guard_breach_count", 0)' in eng_src
    assert "feas_np = feas_np & sc_ok & ed_ok" in eng_src
    assert "sc_ok[vi_f, ai_f] = ok_t" in eng_src
    assert "np.any(tox_m_all" not in eng_src


def test_track_a_and_b_roles_populated() -> None:
    """Track A/B NSGA-III returns all 3 named Track A roles + Track B cross-evaluation."""
    dev = torch.device("cpu")
    coh = load_l2_cohort("4_GBM", dev)
    ta = run_l2_track_nsga3(coh, track="A", pop_size=12, n_gens=2, max_gens=2, n_seeds=1)
    tb = run_l2_track_nsga3(coh, track="B", pop_size=12, n_gens=2, max_gens=2, n_seeds=1)
    assert ta["champion_max_control"] is not None
    assert ta["champion_oar_sparing"] is not None
    assert ta["champion_immune_sparing"] is not None
    assert tb["track_b_cross_eval"] is not None
    for k in ("b_00_tcp", "b_08", "b_18", "b_35", "brenner_tcp"):
        assert k in tb["track_b_cross_eval"]
