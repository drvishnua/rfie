"""Level 2 Phase 2D regression tests for MPC lookahead, Track B anchoring, QP, & rounding."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_mpc_engine import build_l2_virtual_cohort, run_l2_mpc_simulation
from rfie.level2.l2_mpc_helpers import (
    predict_remaining_horizon_etcp,
    repair_sub_ms_gap_rounding,
)
from rfie.level2.l2_physics_core import eval_g2m_anchored_batch
from rfie.simulation.mpc_temporal_actions import ACTION_SPECS, build_temporal_candidate_batch

# Allow importing script helper _solve_l2_convex_qp for direct regression verification.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_l2_phase3_search import _solve_l2_convex_qp


def _make_dummy_posterior(n_draws: int = 128) -> np.ndarray:
    rng = np.random.default_rng(2026)
    alpha = rng.normal(0.30, 0.02, size=n_draws)
    beta = rng.normal(0.03, 0.005, size=n_draws)
    return np.column_stack([np.clip(alpha, 0.15, 0.5), np.clip(beta, 0.01, 0.08)])


def test_remaining_horizon_etcp_ordering_and_zero_oracle() -> None:
    """Unsaturated remaining-horizon E[TCP] strictly orders STD_1.10 > STD_1.00 > STD_0.80."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = load_l2_cohort("3_PROSTATE", dev)
    n_fx = cohort.n_std
    d_cur = np.full((1, n_fx), cohort.d_std_gy, dtype=np.float64)
    t_cur = np.array([[((i // 5) * 7 + (i % 5)) * 24.0 for i in range(n_fx)]], dtype=np.float64)
    dr_cur = np.full((1, n_fx), 360.0, dtype=np.float64)
    m_cur = np.ones((1, n_fx), dtype=bool)
    d_c, t_c, dr_c, m_c, _ = build_temporal_candidate_batch(
        d_cur, t_cur, dr_cur, m_cur, end_k=5, e_tcp_cur=np.array([0.0])
    )
    n_p = 32
    kin = cohort.kinetics
    # Center alpha around regime where TCP is unsaturated (0.05 < TCP < 0.95).
    pf_t = {
        "n0_default": torch.full((n_p,), 1.0e7, dtype=torch.float64, device=dev),
        "alpha_s": torch.linspace(0.22, 0.28, n_p, dtype=torch.float64, device=dev),
        "rho_t_gy": torch.full((n_p,), kin.rho_t_gy, dtype=torch.float64, device=dev),
        "t_k_h": torch.full((n_p,), kin.t_k_h, dtype=torch.float64, device=dev),
        "t_eff_h": torch.full((n_p,), kin.t_eff_h, dtype=torch.float64, device=dev),
        "t_half_t_h": torch.full((n_p,), kin.t_half_t_h, dtype=torch.float64, device=dev),
        "oer_alpha": torch.full((n_p,), kin.oer_alpha, dtype=torch.float64, device=dev),
        "oer_beta": torch.full((n_p,), kin.oer_beta, dtype=torch.float64, device=dev),
        "f_s0": torch.full((n_p,), kin.f_s0, dtype=torch.float64, device=dev),
        "f_r0": torch.full((n_p,), kin.f_r0, dtype=torch.float64, device=dev),
        "f_h0": torch.full((n_p,), kin.f_h0, dtype=torch.float64, device=dev),
    }
    w_pf = np.full((1, n_p), 1.0 / n_p, dtype=np.float64)
    ev_mask = np.ones((1, len(ACTION_SPECS)), dtype=bool)
    e_tcp = predict_remaining_horizon_etcp(
        d_c, t_c, dr_c, m_c, ev_mask, np.array([0.0]), pf_t, w_pf, kin, dev, m_pred=16
    )
    names = [nm for nm, _, _ in ACTION_SPECS]
    t08 = float(e_tcp[0, names.index("STD_0.80")])
    t10 = float(e_tcp[0, names.index("STD_1.00")])
    t11 = float(e_tcp[0, names.index("STD_1.10")])
    assert t11 > t10 > t08, f"Expected STD_1.10 > STD_1.00 > STD_0.80, got {t11}, {t10}, {t08}"


def test_mpc_telemetry_counts_match_rates_and_zero_oracle_leakage() -> None:
    """Verify no_safe_action_count == rate * tot_dec and fixed_obs keeps controller blind."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = load_l2_cohort("3_PROSTATE", dev)
    post = _make_dummy_posterior(128)
    ol = {
        "doses": [cohort.d_std_gy] * cohort.n_std,
        "starts_h": [float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(cohort.n_std)],
        "dose_rate_gy_h": 360.0,
    }
    vp1 = build_l2_virtual_cohort(cohort, post, v_patients=6, seed=901)
    vp2 = build_l2_virtual_cohort(cohort, post, v_patients=6, seed=901)
    # Perturb hidden true tumour kinetics in vp2; fixed observations must yield identical actions.
    vp2.kinetics["alpha_s"] = vp2.kinetics["alpha_s"] * 0.65
    vp2.kinetics["n0_default"] = vp2.kinetics["n0_default"] * 5.0
    fixed_obs = (np.full(6, 5.0, dtype=np.float64), np.full(6, 0.25, dtype=np.float64))

    tel1 = run_l2_mpc_simulation(
        cohort, vp1, ol, post, n_particles=16, vp_chunk_size=6,
        m_pred_lookahead=8, seed=77, device=dev, fixed_obs_override=fixed_obs,
    )
    tel2 = run_l2_mpc_simulation(
        cohort, vp2, ol, post, n_particles=16, vp_chunk_size=6,
        m_pred_lookahead=8, seed=77, device=dev, fixed_obs_override=fixed_obs,
    )
    assert tel1.total_decision_points > 0
    assert tel1.no_safe_action_count == pytest.approx(
        tel1.no_safe_action_rate * tel1.total_decision_points, abs=1e-9
    )
    np.testing.assert_allclose(tel1.sim.d_delivered_mpc, tel2.sim.d_delivered_mpc, atol=0.0)


def test_gbm_week1_rounding_repair_avoids_spurious_halt() -> None:
    """Repairing a 3.9994 h legacy JSON gap eliminates spurious 100% week-1 EARLY_STOP."""
    d_arr = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    t_arr = np.array([0.0, 4.0 + 2.0 / 360.0 - 0.0006, 24.0], dtype=np.float64)
    dr_arr = np.array([360.0, 360.0, 360.0], dtype=np.float64)
    t_rep, n_fix = repair_sub_ms_gap_rounding(d_arr, t_arr, dr_arr, min_gap_h=4.0, tol_h=0.01)
    assert n_fix == 1
    assert (t_rep[1] - (t_rep[0] + d_arr[0] / dr_arr[0])) >= 4.0

    # End-to-end check on real 4_GBM track_a_immune_sparing if Phase 3 JSON exists locally.
    p3_p = REPO_ROOT / "results" / "level2" / "l2_phase3_search_summary.json"
    if not p3_p.is_file():
        return
    p3 = json.loads(Path(p3_p).read_text(encoding="utf-8"))
    ol = p3["configs"]["4_GBM"]["candidate_roles"].get("track_a_immune_sparing")
    if ol is None:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = load_l2_cohort("4_GBM", dev)
    post = _make_dummy_posterior(64)
    vp = build_l2_virtual_cohort(cohort, post, v_patients=4, seed=42)
    tel = run_l2_mpc_simulation(
        cohort, vp, ol, post, n_particles=16, vp_chunk_size=4,
        m_pred_lookahead=8, seed=42, device=dev,
    )
    assert tel.no_sched_feas_halt_count == 0


def test_g2m_anchored_blocks_unphysical_oxic_lq_jump() -> None:
    """With log10_n_surv_base from 4-state ODE, tcp_base=0.0 stays near 0.0 (never 0.9998)."""
    # Exact 24 h cadence yields delta_log_kill_vs_24h == 0.0.
    d24 = np.full((1, 5), 2.0, dtype=np.float64)
    t24 = np.array([[0.0, 24.0 + 2.0 / 360.0, 48.0 + 4.0 / 360.0, 72.0 + 6.0 / 360.0, 96.0 + 8.0 / 360.0]], dtype=np.float64)  # noqa: E501
    dr24 = np.full((1, 5), 360.0, dtype=np.float64)
    m24 = np.ones((1, 5), dtype=bool)
    _, dk24, pk24, _ = eval_g2m_anchored_batch(
        d24, t24, dr24, m24, np.array([0.0]),
        alpha=0.15, beta=0.08333, t_k_h=1008.0, t_eff_h=480.0, b_arrest=1.8,
        log10_n_surv_base_np=np.array([5.0]),
    )
    assert abs(float(dk24[0])) < 1e-12
    assert float(pk24[0]) < 0.40

    # Prostate 36.6 Gy / 7 fx ultra-short schedule with large true surviving clonogens (1e5).
    d_pr = np.array([[1.1338, 3.0059, 4.1582, 5.656, 6.9687, 7.9605, 7.733]], dtype=np.float64)
    t_pr = np.array([[0.0, 4.019, 9.003, 16.016, 20.111, 26.945, 37.938]], dtype=np.float64)
    dr_pr = np.full((1, 7), 360.0, dtype=np.float64)
    m_pr = np.ones((1, 7), dtype=bool)
    tg, dk, pk, tbr = eval_g2m_anchored_batch(
        d_pr, t_pr, dr_pr, m_pr, np.array([0.0]),
        alpha=0.15, beta=0.15 / 1.8, t_k_h=1008.0, t_eff_h=480.0, b_arrest=1.8,
        log10_n_surv_base_np=np.array([5.0]),
    )
    assert float(tg[0]) < 1e-6, f"Unphysical Track B jump: tcp_g2m={tg[0]}"
    assert float(tbr[0]) < 1e-6, f"Unphysical Brenner jump: tcp_br={tbr[0]}"
    assert abs(float(dk[0])) <= 2.0
    assert float(pk[0]) < 0.40


def test_convex_qp_fixed_total_dose_and_post_round_violation() -> None:
    """Convex QP enforces exact total dose & zero post-round primal violation on d_round."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for cid in ("3_PROSTATE", "4_GBM"):
        cohort = load_l2_cohort(cid, dev)
        qp = _solve_l2_convex_qp(cohort, dev)
        expected_tot = cohort.n_std * cohort.d_std_gy
        assert qp["d_total_rounded_gy"] == pytest.approx(expected_tot, abs=1e-3)
        assert qp["post_round_primal_violation"] <= 1e-6
        assert qp["post_round_oar_feasible"] is True
