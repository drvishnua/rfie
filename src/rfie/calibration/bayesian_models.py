"""Hierarchical Bayesian survival models, Adaptive HMC, & Yao (2018) grouped stacking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import optimize

from rfie.calibration.calibration_data import CalibrationRecord
from rfie.calibration.hmc_sampler import (
    check_convergence_gates,
    compute_binary_mcse,
    compute_split_rhat_ess,
    run_adaptive_hmc,
    summarize_ab,
)
from rfie.physics.tumor_ode_cuda import SiteKineticsParams, load_site_kinetics_dict

__all__ = [
    "check_convergence_gates",
    "compute_binary_mcse",
    "compute_split_rhat_ess",
    "fit_and_stack_survival_models",
    "optimize_stacking_weights",
    "sample_site_posterior_draws",
]

_MODELS: tuple[str, ...] = ("LQ", "LQL", "USC", "IndRep")


def _extract_sf_arrays(
    records: list[CalibrationRecord],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (dose_gy, neg_ln_sf) pairs from in_vitro records (direct SF or alpha/beta at 2Gy)."""
    doses: list[float] = []
    nlsf: list[float] = []
    for r in records:
        if r.dose_gy is not None and r.surviving_fraction is not None and r.surviving_fraction > 0:
            doses.append(float(r.dose_gy))
            nlsf.append(-math.log(max(float(r.surviving_fraction), 1e-12)))
        elif r.alpha_gy_inv is not None and r.beta_gy_inv2 is not None:
            d_ref = 2.0
            val = max(0.0, float(r.alpha_gy_inv) * d_ref + float(r.beta_gy_inv2) * (d_ref**2))
            doses.append(d_ref)
            nlsf.append(val)
    return np.asarray(doses, dtype=np.float64), np.asarray(nlsf, dtype=np.float64)


def _predict_neg_ln_sf(model: str, d: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Predict -ln(SF) in unconstrained log-space theta=[log_a, log_b, z_extra, log_sig]."""
    alpha = torch.exp(theta[0])
    beta = torch.exp(theta[1])
    extra = theta[2]
    if model == "LQ":
        return alpha * d + beta * (d ** 2)
    if model == "LQL":
        delta = torch.exp(extra)
        x = delta * d
        g_lql = torch.where(
            x < 1e-4,
            1.0 - x / 3.0 + (x**2) / 12.0,
            2.0 * (x + torch.expm1(-x)) / torch.clamp(x**2, min=1e-12),
        )
        return alpha * d + beta * g_lql * (d ** 2)
    if model == "USC":
        d_t = 4.0 + 10.0 * torch.sigmoid(extra)
        s_t = alpha + 2.0 * beta * d_t
        return torch.where(
            d <= d_t,
            alpha * d + beta * (d**2),
            s_t * (d - d_t) + alpha * d_t + beta * (d_t**2),
        )
    k_hrs = 2.0 * torch.sigmoid(extra)
    alpha_eff = alpha * (1.0 + k_hrs * torch.exp(-d / 0.5))
    return alpha_eff * d + beta * (d ** 2)


def _log_posterior(
    model: str, theta: torch.Tensor, d: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    pred = _predict_neg_ln_sf(model, d, theta)
    sigma = torch.exp(theta[3])
    ll = -0.5 * torch.sum(((y - pred) / sigma) ** 2 + 2.0 * theta[3] + math.log(2.0 * math.pi))
    mu_ex = math.log(0.20) if model == "LQL" else 0.0
    sd_ex = 0.65 if model == "LQL" else 1.2
    lp = (
        -0.5 * ((theta[0] - math.log(0.30)) / 0.70) ** 2
        - 0.5 * ((theta[1] - math.log(0.035)) / 0.80) ** 2
        - 0.5 * ((theta[2] - mu_ex) / sd_ex) ** 2
        - 0.5 * ((theta[3] - 0.0) / 0.80) ** 2
    )
    return ll + lp


def _run_adaptive_hmc(
    model: str,
    d_np: np.ndarray,
    y_np: np.ndarray,
    *,
    seed: int,
    n_draws: int,
    n_chains: int = 4,
    warmup: int = 140,
    n_leapfrog: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    raw, diag = run_adaptive_hmc(
        _log_posterior, model, d_np, y_np,
        seed=seed, n_draws=n_draws, n_chains=n_chains, warmup=warmup, n_leapfrog=n_leapfrog,
    )
    phys = raw.copy()
    phys[:, 0] = np.exp(raw[:, 0])
    phys[:, 1] = np.exp(raw[:, 1])
    return phys, diag


def _eval_lpd(model: str, draws: np.ndarray, d_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Compute pointwise log predictive density [N_val] across posterior draws."""
    d_t = torch.tensor(d_val, dtype=torch.float64)
    y_t = torch.tensor(y_val, dtype=torch.float64)
    lpds = []
    for th_np in draws[:128]:
        th = torch.tensor(th_np, dtype=torch.float64)
        th_log = th.clone()
        th_log[0] = math.log(max(float(th_np[0]), 1e-8))
        th_log[1] = math.log(max(float(th_np[1]), 1e-8))
        pred = _predict_neg_ln_sf(model, d_t, th_log)
        sig = torch.exp(th_log[3])
        lp = -0.5 * (((y_t - pred) / sig) ** 2 + 2.0 * th_log[3] + math.log(2.0 * math.pi))
        lpds.append(lp.numpy())
    mat = np.stack(lpds, axis=0)
    m_max = np.max(mat, axis=0, keepdims=True)
    return np.asarray(
        (m_max + np.log(np.mean(np.exp(mat - m_max), axis=0, keepdims=True))).squeeze(0),
        dtype=np.float64,
    )


def optimize_stacking_weights(lpd_matrix: np.ndarray) -> np.ndarray:
    """Yao (2018) Bayesian stacking simplex weights over [N_obs, M] ELPD matrix."""
    _n_obs, m = lpd_matrix.shape
    row_max = np.max(lpd_matrix, axis=1, keepdims=True)
    p_mat = np.exp(lpd_matrix - row_max)

    def _neg_obj(w: np.ndarray) -> float:
        mix = np.maximum(p_mat @ w, 1e-300)
        return -float(np.sum(row_max.squeeze(1) + np.log(mix)))

    def _neg_jac(w: np.ndarray) -> np.ndarray:
        mix = np.maximum(p_mat @ w, 1e-300)
        return np.asarray(-(p_mat / mix[:, None]).sum(axis=0), dtype=np.float64)

    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    res = optimize.minimize(
        _neg_obj, w0, jac=_neg_jac, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w_arr = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    out_w: np.ndarray = w_arr / max(float(np.sum(w_arr)), 1e-12)
    return out_w


def sample_site_posterior_draws(
    site_id: str,
    lq_draws: np.ndarray,
    *,
    seed: int,
    n_draws: int,
) -> dict[str, np.ndarray]:
    """Generate [n_draws] site kinetic parameter draws respecting tumor_kinetics_priors.csv."""
    kin: SiteKineticsParams = load_site_kinetics_dict()[site_id]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, lq_draws.shape[0], size=n_draws)
    a_shift = np.clip(lq_draws[idx, 0] - float(np.mean(lq_draws[:, 0])), -0.05, 0.05)
    alpha_s = np.clip(kin.alpha_s + 0.25 * a_shift, 0.08, 0.65)
    rho_t = np.clip(kin.rho_t_gy * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 1.0, 15.0)
    t_k = np.clip(kin.t_k_h * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 168.0, 1344.0)
    t_eff = np.clip(kin.t_eff_h * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 48.0, 720.0)
    t_half_t = np.clip(kin.t_half_t_h * np.exp(rng.normal(0.0, 0.40, size=n_draws)), 0.25, 3.0)
    kappa_r = np.clip(rng.normal(kin.kappa_r, 0.09, size=n_draws), 0.50, 0.85)
    oer_a = np.clip(rng.normal(kin.oer_alpha, 0.25, size=n_draws), 2.0, 3.0)
    oer_b = np.clip(rng.normal(kin.oer_beta, 0.25, size=n_draws), 2.2, 3.2)
    comp = rng.dirichlet([6.5, 1.5, 2.0], size=n_draws)
    rho_clon = 10.0 ** rng.uniform(5.0, 7.0, size=n_draws)
    n0 = np.clip(rho_clon * kin.v0_cc, 1e6, 1e9)
    return {
        "alpha_s": alpha_s, "rho_t_gy": rho_t, "t_k_h": t_k, "t_eff_h": t_eff,
        "t_half_t_h": t_half_t, "kappa_r": kappa_r, "oer_alpha": oer_a, "oer_beta": oer_b,
        "f_s0": comp[:, 0], "f_r0": comp[:, 1], "f_h0": comp[:, 2], "n0_default": n0,
    }


def fit_and_stack_survival_models(
    records: list[CalibrationRecord],
    proto_a_splits: list[tuple[np.ndarray, np.ndarray]],
    proto_c_folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    set_a_seed: int = 4201,
    set_b_seed: int = 4202,
    n_draws: int = 1000,
    n_draws_b_max: int = 3000,
) -> dict[str, Any]:
    """Fit 4 survival models, compute Protocol A/C ELPD + stacking weights, & sample Set A/B."""
    d_all, y_all = _extract_sf_arrays(records)
    model_elpd_a: dict[str, float] = {}
    model_elpd_c: dict[str, float] = {}
    lpd_c_cols: list[np.ndarray] = []

    for m in _MODELS:
        a_scores: list[float] = []
        for tr, va in proto_a_splits:
            dr_tr, _ = _run_adaptive_hmc(
                m, d_all[tr], y_all[tr], seed=set_a_seed, n_draws=64,
                n_chains=2, warmup=30, n_leapfrog=4,
            )
            a_scores.append(float(np.mean(_eval_lpd(m, dr_tr, d_all[va], y_all[va]))))
        model_elpd_a[m] = round(float(np.mean(a_scores)), 4)

        oof_lpd = np.zeros(len(d_all), dtype=np.float64)
        for tr, va in proto_c_folds:
            dr_tr, _ = _run_adaptive_hmc(
                m, d_all[tr], y_all[tr], seed=set_a_seed, n_draws=64,
                n_chains=2, warmup=30, n_leapfrog=4,
            )
            oof_lpd[va] = _eval_lpd(m, dr_tr, d_all[va], y_all[va])
        model_elpd_c[m] = round(float(np.mean(oof_lpd)), 4)
        lpd_c_cols.append(oof_lpd)

    w_stack = optimize_stacking_weights(np.stack(lpd_c_cols, axis=1))
    draws_a, diag_a = _run_adaptive_hmc("LQ", d_all, y_all, seed=set_a_seed, n_draws=n_draws)
    draws_b, diag_b = _run_adaptive_hmc("LQ", d_all, y_all, seed=set_b_seed, n_draws=n_draws_b_max)
    per_model_diag: dict[str, dict[str, Any]] = {"LQ": {"set_a": diag_a, "set_b": diag_b}}

    rng_s = np.random.default_rng(set_a_seed + 17)
    st_a_parts: list[np.ndarray] = []
    st_b_parts: list[np.ndarray] = []
    for i, m in enumerate(_MODELS):
        if w_stack[i] <= 1e-4:
            continue
        na_m = max(1, round(float(w_stack[i]) * n_draws))
        nb_m = max(1, round(float(w_stack[i]) * n_draws_b_max))
        if m == "LQ":
            da_m, db_m = draws_a, draws_b
        else:
            da_m, d_a_m = _run_adaptive_hmc(
                m, d_all, y_all, seed=set_a_seed + i + 1, n_draws=n_draws
            )
            db_m, d_b_m = _run_adaptive_hmc(
                m, d_all, y_all, seed=set_b_seed + i + 1, n_draws=n_draws_b_max
            )
            per_model_diag[m] = {"set_a": d_a_m, "set_b": d_b_m}
            diag_a["split_rhat_max"] = max(diag_a["split_rhat_max"], d_a_m["split_rhat_max"])
            diag_a["ess_min"] = min(diag_a["ess_min"], d_a_m["ess_min"])
            diag_b["split_rhat_max"] = max(diag_b["split_rhat_max"], d_b_m["split_rhat_max"])
            diag_b["ess_min"] = min(diag_b["ess_min"], d_b_m["ess_min"])
        st_a_parts.append(da_m[rng_s.integers(0, da_m.shape[0], size=na_m)])
        st_b_parts.append(db_m[rng_s.integers(0, db_m.shape[0], size=nb_m)])
    stacked_a = np.concatenate(st_a_parts, axis=0)[:n_draws]
    stacked_b = np.concatenate(st_b_parts, axis=0)[:n_draws_b_max]
    return {
        "sampler_engine": f"rfie_torch_adaptive_hmc_v3 (torch=={torch.__version__})",
        "n_calibration_points": int(d_all.shape[0]),
        "models": {
            m: {"uses_geff_approximation": (m != "LQ"), "elpd_proto_a": model_elpd_a[m],
                "elpd_proto_c": model_elpd_c[m], "stacking_weight": round(float(w_stack[i]), 6)}
            for i, m in enumerate(_MODELS)
        },
        "mcmc_diagnostics": {"set_a": diag_a, "set_b": diag_b, "per_model": per_model_diag},
        "lq_posterior_summary": summarize_ab(draws_a),
        "stacked_posterior_summary": summarize_ab(stacked_a),
        "lq_draws_set_a": stacked_a,
        "lq_draws_set_b": stacked_b,
    }
