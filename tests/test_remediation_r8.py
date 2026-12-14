"""Adversarial regression tests for Sprint R8 (CRITICAL-1,2; MAJOR-3; Sec 5.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

import rfie.search.map_elites_and_cvx as cvx_mod
import rfie.simulation.mpc_particle_controller as mpc_ctrl
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.search.tier2_init import standard_clinical_genome
from rfie.simulation.mpc_particle_filter import liu_west_rejuvenate as orig_rejuv
from rfie.simulation.mpc_temporal_actions import (
    ACTION_SPECS,
    select_safe_action_with_fallback,
)
from rfie.simulation.mpc_temporal_actions import build_temporal_candidate_batch as orig_build
from rfie.simulation.mpc_virtual_patients import generate_paired_virtual_cohort
from rfie.stats.global_sensitivity import compute_morris_ee, compute_sobol_jansen


def test_critical1_post_rejuvenation_tcp_recomputed(monkeypatch: pytest.MonkeyPatch) -> None:
    """e_tcp_w passed to build_temporal_candidate_batch must reflect post-rejuvenation pf_t."""
    post = np.tile(
        np.array([[0.25, 10.0, 672.0, 200.0, 1.0, 0.70, 2.5, 2.7, 0.7, 0.2, 0.1, 1e7]], dtype=np.float64),  # noqa: E501
        (128, 1),
    )
    g_std = standard_clinical_genome("3_PROSTATE")
    vp = generate_paired_virtual_cohort("3_PROSTATE", 2, post, seed=981)
    # Force strong observation signal so ESS < 0.5 * N_p triggers rejuvenation at week 0.
    vp.obs_noise_v_log[:, 0] = -8.0

    captured: dict[str, Any] = {}

    def _spy_rejuv(pf_t: dict[str, torch.Tensor], w_pf: np.ndarray, r_idx: np.ndarray, rows: np.ndarray, rng: np.random.Generator, *, delta: float = 0.98) -> None:  # noqa: E501
        orig_rejuv(pf_t, w_pf, r_idx, rows, rng, delta=delta)
        # Shift alpha_s drastically upward on rejuvenated particles to expose any stale tcp_pf_w.
        pf_t["alpha_s"].view(2, 16)[rows] = 0.60
        captured["rejuv_pf"] = {k: v.clone() for k, v in pf_t.items()}
        captured["rejuv_rows"] = rows.copy()

    def _spy_build(d_c: np.ndarray, t_c: np.ndarray, dr_c: np.ndarray, m_c: np.ndarray, end_k: int, e_tcp_cur: np.ndarray) -> Any:  # noqa: E501
        if "e_tcp_first" not in captured:
            captured["e_tcp_first"] = e_tcp_cur.copy()
            captured["d_pre"] = d_c[:, :end_k].copy()
            captured["t_pre"] = t_c[:, :end_k].copy()
            captured["dr_pre"] = dr_c[:, :end_k].copy()
            captured["m_pre"] = m_c[:, :end_k].copy()
        return orig_build(d_c, t_c, dr_c, m_c, end_k, e_tcp_cur)

    monkeypatch.setattr(mpc_ctrl, "liu_west_rejuvenate", _spy_rejuv)
    monkeypatch.setattr(mpc_ctrl, "build_temporal_candidate_batch", _spy_build)
    mpc_ctrl.run_mpc_simulation(vp, g_std, g_std, post, n_particles=16, seed=982, device=torch.device("cpu"))  # noqa: E501

    assert "rejuv_pf" in captured
    dev = torch.device("cpu")
    base_kin = load_site_kinetics_dict()["PROSTATE"]
    pf_idx = torch.repeat_interleave(torch.arange(2, dtype=torch.long), 16)
    _, _, tcp_fresh = mpc_ctrl._eval_ode_chunked(
        torch.tensor(captured["d_pre"], dtype=torch.float64),
        torch.tensor(captured["t_pre"], dtype=torch.float64),
        torch.tensor(captured["dr_pre"], dtype=torch.float64),
        torch.tensor(captured["m_pre"], dtype=torch.bool),
        pf_idx, base_kin, captured["rejuv_pf"], dev,
    )
    exp_e_tcp = tcp_fresh.numpy().reshape(2, 16).mean(axis=1)
    assert np.allclose(captured["e_tcp_first"], exp_e_tcp, atol=1e-12, rtol=1e-12)


def test_critical2_no_safe_action_explicit_and_no_early_ok_bypass() -> None:
    """NO_SAFE_FEASIBLE_ACTION must log residual breaches and halt if no non-esc is sched_feas."""
    n_act = len(ACTION_SPECS)
    stop_idx = n_act - 1
    feas = np.zeros((1, n_act), dtype=bool)
    p_comp = np.full((1, n_act), 0.12, dtype=np.float64)
    p_comp[0, 0] = 0.095  # Exceeds comp_std_guard=0.080 -> residual guard breach!
    tel_a: dict[str, int] = {}
    best_a, fb_a = select_safe_action_with_fallback(
        feas, np.ones((1, n_act)), p_comp, np.array([0.080]), np.array([False]),
        sched_feas=np.ones((1, n_act), dtype=bool),
        oar_ok=np.ones((1, n_act), dtype=bool),
        comp_ok=np.zeros((1, n_act), dtype=bool),
        telemetry_out=tel_a,
    )
    assert bool(fb_a[0]) and int(best_a[0]) == 0
    assert tel_a["no_safe_action_count"] == 1
    assert tel_a["residual_guard_breach_count"] == 1
    assert tel_a["n_all_fail_comp_guard"] == 1

    # Case B: all non-escalating actions (including STD_1.00) fail sched_feas -> must halt!
    sched_feas = np.zeros((1, n_act), dtype=bool)
    sched_feas[0, stop_idx] = True
    tel_b: dict[str, int] = {}
    best_b, fb_b = select_safe_action_with_fallback(
        feas, np.ones((1, n_act)), p_comp, np.array([0.080]), np.array([False]),
        sched_feas=sched_feas, telemetry_out=tel_b,
    )
    assert bool(fb_b[0]) and int(best_b[0]) == stop_idx
    assert tel_b["no_sched_feas_halt_count"] == 1


def test_major3_sobol_nboot_2000_and_spearman_concordance() -> None:
    """Vectorized Sobol n_boot=2000 and Morris design metadata + Spearman rho must be valid."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(77)
    n, d = 64, 4
    xa = rng.random((n, d))
    xb = rng.random((n, d))
    w = np.array([3.0, 1.5, 0.4, 0.1])
    ya = xa @ w
    yb = xb @ w
    yab = np.column_stack([np.where(np.arange(d) == j, xb, xa) @ w for j in range(d)])
    sob = compute_sobol_jansen(ya, yb, yab, n_boot=2000, seed=11)
    assert len(sob["S_Ti_ci95"]) == d
    mor = compute_morris_ee(lambda m: m @ w, np.tile([0.0, 1.0], (d, 1)), r_traj=20, seed=12)
    assert mor["pos_step_frac_meaning"] == "DESIGN_STEP_DIRECTION_BALANCE_NOT_EFFECT_DIRECTION"
    rho = float(spearmanr(mor["mu_star"], sob["S_Ti"]).statistic)
    assert -1.0 <= rho <= 1.0 and rho > 0.8


def test_sec54_cvx_verified_requires_post_round_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Convex QP verified flag must turn False if post-round KKT residual exceeds 1e-6."""
    orig_kkt = cvx_mod._kkt_residual_box_sum
    calls = {"n": 0}

    def _bad_post_kkt(d: np.ndarray, grad: np.ndarray, lo: float, hi: float) -> float:
        calls["n"] += 1
        # Even-numbered calls are post_kkt inside run_convex_benchmark_all_configs.
        return 1.0 if calls["n"] % 2 == 0 else orig_kkt(d, grad, lo, hi)

    monkeypatch.setattr(cvx_mod, "_kkt_residual_box_sum", _bad_post_kkt)
    monkeypatch.setattr(cvx_mod, "evaluate_config_cuda", lambda *a, **kw: type("R", (), {
        "is_feasible": [True], "tcp_eot": torch.tensor([0.01]),
        "p_plus_indep": torch.tensor([0.01]), "ntcp_by_organ": {"rectum": torch.tensor([0.01])},
    })())
    res = cvx_mod.run_convex_benchmark_all_configs(cohort=None, device=torch.device("cpu"))
    assert res["configs"]["3_PROSTATE"]["included_in_reference_optima"] is False
    assert res["configs"]["3_PROSTATE"]["status"] == "INFEASIBLE_OR_UNCONVERGED"
