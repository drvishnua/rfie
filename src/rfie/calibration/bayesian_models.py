"""Hierarchical Bayesian survival models, Adaptive HMC, & Yao (2018) grouped stacking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import optimize

from rfie.calibration.calibration_data import CalibrationRecord
from rfie.physics.tumor_ode_cuda import SiteKineticsParams, load_site_kinetics_dict

_MODELS: tuple[str, ...] = ("LQ", "LQL", "USC", "IndRep")


def compute_split_rhat_ess(chains: np.ndarray) -> tuple[float, float]:
    """Compute Gelman-Rubin split R-hat and effective sample size across [C, N] chains."""
    c, n = chains.shape
    half = n // 2
    if half < 4:
        return 1.0, float(c * n)
    split = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    m, s_n = split.shape
    chain_means = np.mean(split, axis=1)
    w_var = float(np.mean(np.var(split, axis=1, ddof=1)))
    b_var = float(s_n * np.var(chain_means, ddof=1))
    var_hat = ((s_n - 1.0) / s_n) * w_var + (1.0 / s_n) * b_var
    rhat = math.sqrt(max(var_hat / max(w_var, 1e-18), 1.0))

    # Lag-1..K autocorrelation ESS estimate.
    centered = split - chain_means[:, None]
    v_c = np.maximum(np.var(split, axis=1, ddof=0), 1e-18)
    max_lag = min(50, s_n // 2)
    rho_sum = 0.0
    for lag in range(1, max_lag):
        ac = float(np.mean(centered[:, :-lag] * centered[:, lag:] / v_c[:, None]))
        if ac <= 0.0:
            break
        rho_sum += 2.0 * ac
    ess = float((m * s_n) / max(1.0 + rho_sum, 1.0))
    return rhat, ess


def compute_binary_mcse(indicators: np.ndarray, ess: float | None = None) -> float:
    """Compute Monte Carlo standard error for binary decision indicators."""
    p = float(np.mean(indicators))
    n_eff = float(ess) if ess is not None else float(indicators.size)
    return math.sqrt(max(p * (1.0 - p), 0.0) / max(n_eff, 1.0))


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
    """Predict -ln(SF) for LQ, LQL (Guerrero-Li), USC (Park), or IndRep (Joiner)."""
    # theta = [alpha, beta, extra_param, log_sigma]
    alpha = torch.clamp(theta[0], min=0.01, max=1.5)
    beta = torch.clamp(theta[1], min=0.001, max=0.5)
    extra = theta[2]
    if model == "LQ":
        return alpha * d + beta * (d ** 2)
    if model == "LQL":
        delta = torch.clamp(torch.exp(extra), min=1e-4, max=2.0)
        x = delta * d
        g_lql = torch.where(
            x < 1e-4,
            1.0 - x / 3.0 + (x**2) / 12.0,
            2.0 * (x + torch.expm1(-x)) / torch.clamp(x**2, min=1e-12),
        )
        return alpha * d + beta * g_lql * (d ** 2)
    if model == "USC":
        d_t = torch.clamp(4.0 + 10.0 * torch.sigmoid(extra), min=4.0, max=14.0)
        s_t = alpha + 2.0 * beta * d_t
        return torch.where(d <= d_t, alpha * d + beta * (d**2), s_t * (d - d_t) + alpha * d_t + beta * (d_t**2))  # noqa: E501
    # IndRep (Joiner): extra modulates low-dose hypersensitivity alpha_s.
    k_hrs = 2.0 * torch.sigmoid(extra)
    alpha_eff = alpha * (1.0 + k_hrs * torch.exp(-d / 0.5))
    return alpha_eff * d + beta * (d ** 2)


def _log_posterior(
    model: str, theta: torch.Tensor, d: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    pred = _predict_neg_ln_sf(model, d, theta)
    sigma = torch.clamp(torch.exp(theta[3]), min=0.05, max=5.0)
    ll = -0.5 * torch.sum(((y - pred) / sigma) ** 2 + 2.0 * torch.log(sigma) + math.log(2.0 * math.pi))  # noqa: E501
    # Weakly informative biophysical priors centered at nominal solid-tumor anchor.
    lp = (
        -0.5 * ((theta[0] - 0.30) / 0.25) ** 2
        - 0.5 * ((theta[1] - 0.035) / 0.05) ** 2
        - 0.5 * (theta[2] / 1.5) ** 2
        - 0.5 * ((theta[3] - 0.0) / 1.0) ** 2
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
    warmup: int = 40,
    n_leapfrog: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Laplace-initialized Adaptive HMC sampler (rfie_torch_adaptive_hmc_v1)."""
    d_t = torch.tensor(d_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)

    # Exact MAP via L-BFGS-B for Laplace center.
    def _neg_lp_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        xv = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        nll = -_log_posterior(model, xv, d_t, y_t)
        gx = torch.autograd.grad(nll, xv)[0]
        return float(nll.item()), gx.detach().numpy()

    res_map = optimize.minimize(
        _neg_lp_and_grad, np.array([0.30, 0.035, 0.0, 0.0], dtype=np.float64),
        jac=True, method="L-BFGS-B",
        bounds=[(0.05, 1.2), (0.002, 0.3), (-4.0, 4.0), (-2.5, 2.0)],
    )
    center = torch.tensor(res_map.x, dtype=torch.float64)
    # Diagonal Laplace preconditioning scales at MAP center.
    xc = center.clone().requires_grad_(True)
    lp_c = -_log_posterior(model, xc, d_t, y_t)
    g_c = torch.autograd.grad(lp_c, xc, create_graph=True)[0]
    h_diag = torch.stack([torch.autograd.grad(g_c[j], xc, retain_graph=(j < 3))[0][j] for j in range(4)])  # noqa: E501
    scales = torch.clamp(1.0 / torch.sqrt(torch.clamp(h_diag.detach(), min=1.0)), min=0.005, max=1.5)  # noqa: E501

    thin = 3 if n_draws >= 250 else 1
    per_chain = max(16, math.ceil((n_draws * thin) / n_chains))
    rng = np.random.default_rng(seed)
    chains = np.zeros((n_chains, per_chain, 4), dtype=np.float64)

    for c_i in range(n_chains):
        z = torch.tensor(rng.normal(0.0, 0.25, size=4), dtype=torch.float64)
        step = 0.15
        for it in range(warmup + per_chain):
            p = torch.tensor(rng.normal(0.0, 1.0, size=4), dtype=torch.float64)
            z_cur, p_cur = z.clone(), p.clone()

            def _grad_z(zv: torch.Tensor) -> tuple[float, torch.Tensor]:
                z_req = zv.detach().clone().requires_grad_(True)
                lp = _log_posterior(model, center + z_req * scales, d_t, y_t)
                g_z = torch.autograd.grad(lp, z_req)[0]
                return float(lp.item()), g_z.detach()

            lp_cur, g = _grad_z(z_cur)
            p_next = p_cur + 0.5 * step * g
            z_next = z_cur
            for l_i in range(n_leapfrog):
                z_next = z_next + step * p_next
                lp_new, g = _grad_z(z_next)
                if l_i < n_leapfrog - 1:
                    p_next = p_next + step * g
            p_next = p_next + 0.5 * step * g
            h_cur = -lp_cur + 0.5 * float(torch.sum(p_cur**2))
            h_new = -lp_new + 0.5 * float(torch.sum(p_next**2))
            if math.isfinite(h_new) and math.log(max(float(rng.random()), 1e-12)) < (h_cur - h_new):
                z = z_next
            if it < warmup:
                acc_prob = min(1.0, math.exp(min(0.0, h_cur - h_new))) if math.isfinite(h_new) else 0.0  # noqa: E501
                step = float(np.clip(step * math.exp(0.08 * (acc_prob - 0.65)), 1e-3, 0.5))
            else:
                chains[c_i, it - warmup] = (center + z * scales).numpy()

    thinned = chains[:, ::thin, :]
    active_dims = (0, 1, 3) if model == "LQ" else (0, 1, 2, 3)
    rhat_max = max(compute_split_rhat_ess(thinned[:, :, j])[0] for j in active_dims)
    ess_min = min(compute_split_rhat_ess(thinned[:, :, j])[1] for j in active_dims)
    flat = thinned.reshape(-1, 4)[:n_draws]
    return flat, {"split_rhat_max": round(rhat_max, 4), "ess_min": round(ess_min, 1)}


def _eval_lpd(model: str, draws: np.ndarray, d_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Compute pointwise log predictive density [N_val] across posterior draws."""
    d_t = torch.tensor(d_val, dtype=torch.float64)
    y_t = torch.tensor(y_val, dtype=torch.float64)
    lpds = []
    for th_np in draws[:64]:
        th = torch.tensor(th_np, dtype=torch.float64)
        pred = _predict_neg_ln_sf(model, d_t, th)
        sig = torch.clamp(torch.exp(th[3]), min=0.05, max=5.0)
        lp = -0.5 * (((y_t - pred) / sig) ** 2 + 2.0 * torch.log(sig) + math.log(2.0 * math.pi))
        lpds.append(lp.numpy())
    mat = np.stack(lpds, axis=0)  # [S, N_val]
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
    # Calibrated in-vitro alpha/beta shifts combined softly with site clinical anchor priors.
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
    n_draws_b_max: int = 2000,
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
                m, d_all[tr], y_all[tr], seed=set_a_seed, n_draws=48,
                n_chains=2, warmup=15, n_leapfrog=3,
            )
            a_scores.append(float(np.mean(_eval_lpd(m, dr_tr, d_all[va], y_all[va]))))
        model_elpd_a[m] = round(float(np.mean(a_scores)), 4)

        oof_lpd = np.zeros(len(d_all), dtype=np.float64)
        for tr, va in proto_c_folds:
            dr_tr, _ = _run_adaptive_hmc(
                m, d_all[tr], y_all[tr], seed=set_a_seed, n_draws=48,
                n_chains=2, warmup=15, n_leapfrog=3,
            )
            oof_lpd[va] = _eval_lpd(m, dr_tr, d_all[va], y_all[va])
        model_elpd_c[m] = round(float(np.mean(oof_lpd)), 4)
        lpd_c_cols.append(oof_lpd)

    w_stack = optimize_stacking_weights(np.stack(lpd_c_cols, axis=1))
    draws_a, diag_a = _run_adaptive_hmc("LQ", d_all, y_all, seed=set_a_seed, n_draws=n_draws)
    draws_b, diag_b = _run_adaptive_hmc("LQ", d_all, y_all, seed=set_b_seed, n_draws=n_draws_b_max)
    return {
        "sampler_engine": f"rfie_torch_adaptive_hmc_v1 (torch=={torch.__version__})",
        "n_calibration_points": int(d_all.shape[0]),
        "models": {
            m: {"uses_geff_approximation": (m != "LQ"), "elpd_proto_a": model_elpd_a[m],
                "elpd_proto_c": model_elpd_c[m], "stacking_weight": round(float(w_stack[i]), 6)}
            for i, m in enumerate(_MODELS)
        },
        "mcmc_diagnostics": {"set_a": diag_a, "set_b": diag_b},
        "lq_draws_set_a": draws_a,
        "lq_draws_set_b": draws_b,
    }
