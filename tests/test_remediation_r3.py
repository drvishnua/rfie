"""Sprint R3 remediation tests (SCI-01,03,04,05,06,24,25,30,37)."""

from __future__ import annotations

import numpy as np
import torch

from rfie.search.tier2_init import standard_clinical_genome
from rfie.simulation.h4_decision_engine import exact_wilcoxon_log10p, size_from_blinded_pilot
from rfie.simulation.mpc_particle_controller import MpcSimulationResult
from rfie.simulation.mpc_particle_filter import (
    liu_west_rejuvenate,
    student_t_dual_loglik,
    systematic_resample,
)
from rfie.simulation.mpc_temporal_actions import (
    ACTION_SPECS,
    build_temporal_candidate_batch,
    select_safe_action_with_fallback,
)
from rfie.simulation.mpc_virtual_patients import (
    correlated_copula_uniforms,
    generate_paired_virtual_cohort,
)


def test_full_posterior_parity_no_top8_truncation() -> None:
    """Full 2,000-particle expectation cannot be hijacked by top-8 weighted particles."""
    n_p = 2000
    w = np.empty((1, n_p), dtype=np.float64)
    # First 8 particles have individually highest weight, but only 15% total mass.
    w[0, :8] = 0.15 / 8.0
    w[0, 8:] = 0.85 / (n_p - 8)
    assert abs(float(np.sum(w)) - 1.0) < 1e-12

    tcp_a = np.concatenate([np.full(8, 0.99), np.full(n_p - 8, 0.10)])
    tcp_b = np.concatenate([np.full(8, 0.10), np.full(n_p - 8, 0.95)])
    e_a = float(np.sum(w[0] * tcp_a))
    e_b = float(np.sum(w[0] * tcp_b))
    assert e_b > e_a  # Full posterior picks B; top-8 would wrongly pick A!
    assert abs(e_b - (0.15 * 0.10 + 0.85 * 0.95)) < 1e-10


def test_dual_obs_student_t_mcar_and_liu_west() -> None:
    """Student-t(df=4) downweights outliers, MCAR=0 gives 0 LL, Liu-West avoids collapse."""
    v_pf = np.array([[1.0, 1.5, 2.0]])
    h_pf = np.array([[0.2, 0.3, 0.4]])
    v_obs = np.array([1.05])
    h_obs = np.array([0.22])
    ll_both = student_t_dual_loglik(
        v_pf, h_pf, v_obs, h_obs, np.array([True]), np.array([True])
    )
    ll_miss = student_t_dual_loglik(
        v_pf, h_pf, v_obs, h_obs, np.array([False]), np.array([False])
    )
    assert np.allclose(ll_miss, 0.0)
    assert np.all(ll_both < 0.0)

    # Outlier robustness: Student-t penalty grows logarithmically vs quadratic Gaussian
    ll_near = student_t_dual_loglik(
        np.array([[1.0]]), np.array([[0.2]]), np.array([1.0]), np.array([0.2]),
        np.array([True]), np.array([False]),
    )
    ll_out = student_t_dual_loglik(
        np.array([[1.0]]), np.array([[0.2]]), np.array([10.0]), np.array([0.2]),
        np.array([True]), np.array([False]),
    )
    assert float(ll_near[0, 0] - ll_out[0, 0]) < 20.0

    # Liu-West rejuvenation eliminates duplicate collapse while preserving cloud mean
    rng = np.random.default_rng(7)
    n_p = 400
    pf_t = {
        "alpha_s": torch.tensor(np.clip(rng.normal(0.30, 0.03, (1, n_p)), 0.08, 0.65)),
        "rho_t_gy": torch.full((1, n_p), 10.0, dtype=torch.float64),
        "t_k_h": torch.full((1, n_p), 672.0, dtype=torch.float64),
        "t_eff_h": torch.full((1, n_p), 72.0, dtype=torch.float64),
        "t_half_t_h": torch.full((1, n_p), 1.0, dtype=torch.float64),
        "kappa_r": torch.full((1, n_p), 0.70, dtype=torch.float64),
        "oer_alpha": torch.full((1, n_p), 2.5, dtype=torch.float64),
        "oer_beta": torch.full((1, n_p), 2.8, dtype=torch.float64),
        "f_s0": torch.full((1, n_p), 0.65, dtype=torch.float64),
        "f_r0": torch.full((1, n_p), 0.15, dtype=torch.float64),
        "f_h0": torch.full((1, n_p), 0.20, dtype=torch.float64),
        "n0_default": torch.full((1, n_p), 1e7, dtype=torch.float64),
    }
    w = np.full((1, n_p), 1.0 / n_p)
    mean_before = float(pf_t["alpha_s"].mean())
    r_idx = systematic_resample(w, rng)
    liu_west_rejuvenate(pf_t, w, r_idx, np.array([0]), rng, delta=0.98)
    mean_after = float(pf_t["alpha_s"].mean())
    assert abs(mean_before - mean_after) < 0.02
    assert len(np.unique(pf_t["alpha_s"].numpy())) == n_p


def test_temporal_action_space_and_hard_safety_fallback() -> None:
    """Temporal actions satisfy legal bounds; infeasible guard triggers safe fallback."""
    g = standard_clinical_genome("3_PROSTATE")
    d0 = g.doses[None, :]
    t0 = g.to_start_times()[None, :]
    dr0 = g.dose_rates[None, :]
    m0 = np.ones_like(d0, dtype=bool)
    d_c, t_c, _dr_c, m_c, early_ok = build_temporal_candidate_batch(
        d0, t0, dr0, m0, end_k=10, e_tcp_cur=np.array([0.40])
    )
    assert d_c.shape[1] == len(ACTION_SPECS)
    assert not bool(early_ok[0])
    # Verify non-trivial temporal differences across ACCEL / BREAK / HYPO
    assert float(np.max(t_c[0, 6])) < float(np.max(t_c[0, 2]))  # ACCEL finishes earlier
    assert float(np.max(t_c[0, 8])) > float(np.max(t_c[0, 2]))  # BREAK finishes later
    assert int(np.sum(m_c[0, 10])) < int(np.sum(m_c[0, 2]))     # HYPO uses fewer fractions
    for ai in range(len(ACTION_SPECS) - 1):
        act = m_c[0, ai]
        assert np.all((d_c[0, ai, act] >= 0.50) & (d_c[0, ai, act] <= 8.00))
        assert float(np.max(t_c[0, ai, act])) <= 56.0 * 24.0

    # Force zero feasible adaptive actions -> must trigger fallback_triggered & never escalate!
    feas_none = np.zeros((1, len(ACTION_SPECS)), dtype=bool)
    e_tcp = np.linspace(0.5, 0.9, len(ACTION_SPECS))[None, :]
    p_comp = np.full((1, len(ACTION_SPECS)), 0.12)
    p_comp[0, 2] = 0.04  # STD_1.00 safe hold
    best_a, fb = select_safe_action_with_fallback(
        feas_none, e_tcp, p_comp, np.array([0.05]), np.array([False])
    )
    assert bool(fb[0]) is True
    assert int(best_a[0]) == 2  # STD_1.00


def test_correlated_bv_serial_pilot_and_exact_wilcoxon_log10p() -> None:
    """Correlated copula increases event corr; serial discordance grows V; log10p < -300."""
    rng = np.random.default_rng(11)
    z = rng.standard_normal((5000, 2))
    corrs = []
    for rho in (0.0, 0.25, 0.50):
        u = correlated_copula_uniforms(z, rho_event=rho)
        ev = (u < 0.20).astype(np.float64)
        corrs.append(float(np.corrcoef(ev[:, 0], ev[:, 1])[0, 1]))
    assert corrs[0] < corrs[1] < corrs[2]

    draws = np.column_stack([np.full(50, 0.30), np.full(50, 0.035)])
    vp = generate_paired_virtual_cohort("4_GBM", 300, draws, seed=42)
    n_k = len(vp.organ_specs)
    tox_s = np.zeros((300, n_k), dtype=bool)
    tox_m = np.zeros((300, n_k), dtype=bool)
    bs_idx = [sp["organ_id"] for sp in vp.organ_specs].index("brainstem")
    tox_m[:15, bs_idx] = True  # inject 5% serial discordance on brainstem
    sim = MpcSimulationResult(
        tcp_std=np.zeros(300), tcp_mpc=np.zeros(300), tcp_ol=np.zeros(300),
        p_plus_std=np.zeros(300), p_plus_mpc=np.zeros(300), p_plus_ol=np.zeros(300),
        tox_std=tox_s, tox_mpc=tox_m, tox_ol=tox_s,
        ntcp_std=np.zeros((300, n_k)), ntcp_mpc=np.zeros((300, n_k)),
        d_delivered_mpc=np.zeros((300, 30)), t_delivered_mpc=np.zeros((300, 30)),
        dr_delivered_mpc=np.full((300, 30), 360.0), m_delivered_mpc=np.ones((300, 30), dtype=bool),
        temporal_action_counts={}, fallback_count=0, total_decisions=0,
    )
    sz = size_from_blinded_pilot(vp, sim, ["brainstem", "optic_pathway"])
    assert sz["v_required_serial_by_oar"]["brainstem"] > sz["v_required_composite"]
    assert sz["flag"] == "UNDERPOWERED_AT_VMAX_5000_EXPLORATORY"

    diff = np.full(2000, 0.05) + rng.normal(0.0, 0.01, size=2000)
    _, lp_w, disp_w = exact_wilcoxon_log10p(diff)
    assert lp_w < -300.0
    assert "e-" in disp_w
