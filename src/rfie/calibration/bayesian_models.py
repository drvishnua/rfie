"""Hierarchical experiment-clustered Bayesian survival models & cluster-level stacking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import optimize

from rfie.calibration.calibration_data import (
    CalibrationRecord,
    protocol_c_cellline_holdout,
    split_direct_vs_derived_records,
)
from rfie.calibration.hmc_sampler import (
    check_convergence_gates,
    compute_binary_mcse,
    compute_chain_binary_mcse,
    compute_split_rhat_ess,
    run_adaptive_hmc,
    summarize_ab,
)
from rfie.physics.tumor_ode_cuda import SiteKineticsParams, load_site_kinetics_dict

__all__ = [
    "check_convergence_gates", "cluster_gaussian_loglik", "compute_binary_mcse",
    "compute_chain_binary_mcse", "compute_split_rhat_ess", "fit_and_stack_survival_models",
    "optimize_stacking_weights", "sample_site_posterior_draws",
]

_MODELS: tuple[str, ...] = ("LQ", "LQL", "USC", "IndRep")


def _extract_direct_sf_arrays(
    records: list[CalibrationRecord],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Extract (dose, -ln(SF), cluster_idx, cluster_keys) strictly from direct_sf records."""
    doses: list[float] = []
    nlsf: list[float] = []
    c_idx: list[int] = []
    c_map: dict[str, int] = {}
    for r in records:
        if r.dose_gy is not None and r.surviving_fraction is not None and r.surviving_fraction > 0.0:  # noqa: E501
            k = r.experiment_identity_key
            if k not in c_map:
                c_map[k] = len(c_map)
            doses.append(float(r.dose_gy))
            nlsf.append(-math.log(max(float(r.surviving_fraction), 1e-12)))
            c_idx.append(c_map[k])
    return (
        np.asarray(doses, dtype=np.float64), np.asarray(nlsf, dtype=np.float64),
        np.asarray(c_idx, dtype=np.int64), list(c_map.keys()),
    )


def _extract_sf_arrays(records: list[CalibrationRecord]) -> tuple[np.ndarray, np.ndarray]:
    d, y, _, _ = _extract_direct_sf_arrays(records)
    return d, y


def _reindex_clusters(c_idx: np.ndarray) -> tuple[torch.Tensor, int]:
    _, inv = np.unique(c_idx, return_inverse=True)
    return torch.tensor(inv, dtype=torch.int64), (int(np.max(inv)) + 1 if inv.size > 0 else 0)


def cluster_gaussian_loglik(
    r: torch.Tensor, c_idx: torch.Tensor, n_clust: int,
    sigma_obs: torch.Tensor, tau_exp: torch.Tensor,
) -> torch.Tensor:
    """Exact O(m_e) Sherman-Morrison marginal log-likelihood per experiment cluster."""
    if n_clust == 0 or r.numel() == 0:
        return torch.tensor(0.0, dtype=torch.float64)
    ones = torch.ones_like(r)
    m_e = torch.zeros(n_clust, dtype=torch.float64).scatter_add_(0, c_idx, ones)
    s1 = torch.zeros(n_clust, dtype=torch.float64).scatter_add_(0, c_idx, r)
    s2 = torch.zeros(n_clust, dtype=torch.float64).scatter_add_(0, c_idx, r * r)
    v_obs = sigma_obs * sigma_obs
    v_exp = tau_exp * tau_exp
    denom = v_obs + m_e * v_exp
    log_det = (m_e - 1.0) * torch.log(v_obs) + torch.log(denom)
    quad = (s2 - (v_exp / denom) * (s1 * s1)) / v_obs
    per_c = -0.5 * (m_e * math.log(2.0 * math.pi) + log_det + quad)
    return per_c


def _predict_neg_ln_sf(model: str, d: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Predict -ln(SF) for theta=[log_a, log_b, z_extra, log_sig_obs, log_tau_exp]."""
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


def _run_cluster_hmc(
    model: str,
    d_np: np.ndarray,
    y_np: np.ndarray,
    c_np: np.ndarray,
    *,
    seed: int,
    n_draws: int,
    n_chains: int = 4,
    warmup: int = 160,
    n_leapfrog: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    c_t, n_clust = _reindex_clusters(c_np)

    def _log_post(m_name: str, theta: torch.Tensor, d: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # noqa: E501
        pred = _predict_neg_ln_sf(m_name, d, theta)
        sig_obs = torch.exp(theta[3])
        tau_exp = torch.exp(theta[4])
        ll = torch.sum(cluster_gaussian_loglik(y - pred, c_t, n_clust, sig_obs, tau_exp))
        mu_ex = math.log(0.20) if m_name == "LQL" else 0.0
        sd_ex = 0.65 if m_name == "LQL" else 1.2
        lp = (
            -0.5 * ((theta[0] - math.log(0.30)) / 0.70) ** 2
            - 0.5 * ((theta[1] - math.log(0.035)) / 0.80) ** 2
            - 0.5 * ((theta[2] - mu_ex) / sd_ex) ** 2
            - 0.5 * ((theta[3] - (-0.5)) / 0.80) ** 2
            - 0.5 * ((theta[4] - (-1.0)) / 0.90) ** 2
        )
        return ll + lp

    raw, diag = run_adaptive_hmc(
        _log_post, model, d_np, y_np,
        seed=seed, n_draws=n_draws, n_chains=n_chains, warmup=warmup, n_leapfrog=n_leapfrog,
        active_dims=(0, 1, 3, 4) if model == "LQ" else (0, 1, 2, 3, 4),
    )
    phys = raw.copy()
    phys[:, 0], phys[:, 1] = np.exp(raw[:, 0]), np.exp(raw[:, 1])
    return phys, diag


def _run_adaptive_hmc(
    model: str, d_np: np.ndarray, y_np: np.ndarray, *,
    c_np: np.ndarray | None = None, seed: int, n_draws: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if c_np is None:
        raise ValueError("Experiment cluster IDs c_np are required (singleton np.arange disallowed)")  # noqa: E501
    return _run_cluster_hmc(model, d_np, y_np, c_np, seed=seed, n_draws=n_draws)


def _eval_cluster_lpd(
    model: str, draws: np.ndarray, d_val: np.ndarray, y_val: np.ndarray, c_val: np.ndarray
) -> np.ndarray:
    """Exact experiment-cluster log predictive density [N_val_clusters] across ALL draws."""
    d_t, y_t = torch.tensor(d_val, dtype=torch.float64), torch.tensor(y_val, dtype=torch.float64)
    c_t, n_c = _reindex_clusters(c_val)
    lpds: list[np.ndarray] = []
    for th_np in draws:
        th_log = torch.tensor(th_np, dtype=torch.float64)
        th_log[0], th_log[1] = math.log(max(float(th_np[0]), 1e-8)), math.log(max(float(th_np[1]), 1e-8))  # noqa: E501
        pred = _predict_neg_ln_sf(model, d_t, th_log)
        lpds.append(cluster_gaussian_loglik(y_t - pred, c_t, n_c, torch.exp(th_log[3]), torch.exp(th_log[4])).numpy())  # noqa: E501
    mat = np.stack(lpds, axis=0)
    m_max = np.max(mat, axis=0, keepdims=True)
    return np.asarray((m_max + np.log(np.mean(np.exp(mat - m_max), axis=0, keepdims=True))).squeeze(0), dtype=np.float64)  # noqa: E501


def optimize_stacking_weights(lpd_matrix: np.ndarray) -> np.ndarray:
    """Yao (2018) Bayesian stacking simplex weights over [N_clusters, M] ELPD matrix."""
    _n_obs, m = lpd_matrix.shape
    row_max = np.max(lpd_matrix, axis=1, keepdims=True)
    p_mat = np.exp(lpd_matrix - row_max)

    def _neg_obj(w: np.ndarray) -> float:
        return -float(np.sum(row_max.squeeze(1) + np.log(np.maximum(p_mat @ w, 1e-300))))

    def _neg_jac(w: np.ndarray) -> np.ndarray:
        mix = np.maximum(p_mat @ w, 1e-300)
        return np.asarray(-(p_mat / mix[:, None]).sum(axis=0), dtype=np.float64)

    res = optimize.minimize(
        _neg_obj, np.full(m, 1.0 / m, dtype=np.float64), jac=_neg_jac, method="SLSQP",
        bounds=[(0.0, 1.0)] * m, constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},  # noqa: E501
    )
    if not bool(res.success):
        raise RuntimeError(f"Stacking optimizer failed: {res.message}")
    w_arr = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    return np.asarray(w_arr / max(float(np.sum(w_arr)), 1e-12), dtype=np.float64)


def _cluster_bootstrap_stacking_cis(
    lpd_matrix: np.ndarray, *, n_boot: int = 500, seed: int = 42
) -> list[tuple[float, float]]:
    n_c, m = lpd_matrix.shape
    rng = np.random.default_rng(seed)
    ws = np.zeros((n_boot, m), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        ws[b] = optimize_stacking_weights(lpd_matrix[idx])
    return [(round(float(np.quantile(ws[:, j], 0.025)), 6), round(float(np.quantile(ws[:, j], 0.975)), 6)) for j in range(m)]  # noqa: E501


def sample_site_posterior_draws(
    site_id: str,
    lq_draws: np.ndarray,
    *,
    seed: int,
    n_draws: int,
    transfer_scale: float = 0.25,
) -> dict[str, np.ndarray]:
    """Generate [n_draws] site kinetic parameter draws via heuristic alpha bridge + priors."""
    kin: SiteKineticsParams = load_site_kinetics_dict()[site_id]
    rng = np.random.default_rng(seed)
    idx = np.arange(n_draws) % lq_draws.shape[0]
    a_shift = np.clip(lq_draws[idx, 0] - float(np.mean(lq_draws[:, 0])), -0.05, 0.05)
    comp = rng.dirichlet([6.5, 1.5, 2.0], size=n_draws)
    return {
        "alpha_s": np.clip(kin.alpha_s + transfer_scale * a_shift, 0.08, 0.65),
        "rho_t_gy": np.clip(kin.rho_t_gy * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 1.0, 15.0),
        "t_k_h": np.clip(kin.t_k_h * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 168.0, 1344.0),
        "t_eff_h": np.clip(kin.t_eff_h * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 48.0, 720.0),
        "t_half_t_h": np.clip(kin.t_half_t_h * np.exp(rng.normal(0.0, 0.40, size=n_draws)), 0.25, 3.0),  # noqa: E501
        "kappa_r": np.clip(rng.normal(kin.kappa_r, 0.09, size=n_draws), 0.50, 0.85),
        "oer_alpha": np.clip(rng.normal(kin.oer_alpha, 0.25, size=n_draws), 2.0, 3.0),
        "oer_beta": np.clip(rng.normal(kin.oer_beta, 0.25, size=n_draws), 2.2, 3.2),
        "f_s0": comp[:, 0], "f_r0": comp[:, 1], "f_h0": comp[:, 2],
        "n0_default": np.clip((10.0 ** rng.uniform(5.0, 7.0, size=n_draws)) * kin.v0_cc, 1e6, 1e9),
    }


def _strip_diag(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("chain_ids", "chains_3d")}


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
    """Fit hierarchical clustered survival models on direct_sf ONLY & run cluster stacking."""
    direct_recs, derived_recs = split_direct_vs_derived_records(records)
    d_all, y_all, c_all, _ = _extract_direct_sf_arrays(direct_recs)
    # Re-index splits onto direct_recs if caller passed full records, or use direct_recs directly
    cl_folds, cl_meta = protocol_c_cellline_holdout(direct_recs)

    model_elpd_a: dict[str, float | None] = {}
    model_elpd_c: dict[str, float] = {}
    model_elpd_cl: dict[str, float] = {}
    lpd_c_clusters: list[np.ndarray] = []

    for m in _MODELS:
        if proto_a_splits and len(direct_recs) == len(records):
            a_sc = [
                float(np.mean(_eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=set_a_seed, n_draws=64, n_chains=2, warmup=40, n_leapfrog=4)[0], d_all[va], y_all[va], c_all[va])))  # noqa: E501
                for tr, va in proto_a_splits
            ]
            model_elpd_a[m] = round(float(np.mean(a_sc)), 4)
        else:
            model_elpd_a[m] = None
        folds_use = proto_c_folds if len(direct_recs) == len(records) else cl_folds
        c_lpds = [
            _eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=set_a_seed, n_draws=64, n_chains=2, warmup=40, n_leapfrog=4)[0], d_all[va], y_all[va], c_all[va])  # noqa: E501
            for tr, va in folds_use
        ]
        cat_c = np.concatenate(c_lpds, axis=0)
        model_elpd_c[m] = round(float(np.mean(cat_c)), 4)
        lpd_c_clusters.append(cat_c)
        cl_lpds = [
            _eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=set_a_seed, n_draws=64, n_chains=2, warmup=40, n_leapfrog=4)[0], d_all[va], y_all[va], c_all[va])  # noqa: E501
            for tr, va in cl_folds
        ]
        model_elpd_cl[m] = round(float(np.mean(np.concatenate(cl_lpds, axis=0))), 4)

    lpd_mat = np.stack(lpd_c_clusters, axis=1)
    w_stack = optimize_stacking_weights(lpd_mat)
    w_cis = _cluster_bootstrap_stacking_cis(lpd_mat, n_boot=500, seed=set_a_seed)

    draws_a, diag_a_raw = _run_cluster_hmc("LQ", d_all, y_all, c_all, seed=set_a_seed, n_draws=n_draws)  # noqa: E501
    draws_b, diag_b_raw = _run_cluster_hmc("LQ", d_all, y_all, c_all, seed=set_b_seed, n_draws=n_draws_b_max)  # noqa: E501
    diag_a, diag_b = _strip_diag(diag_a_raw), _strip_diag(diag_b_raw)
    per_model_diag: dict[str, dict[str, Any]] = {"LQ": {"set_a": diag_a, "set_b": diag_b}}

    st_a_parts, st_b_parts, idx_b_parts = [], [], []
    for i, m in enumerate(_MODELS):
        if w_stack[i] <= 1e-4:
            continue
        na_m, nb_m = max(4, (round(float(w_stack[i]) * n_draws) // 4) * 4), max(4, (round(float(w_stack[i]) * n_draws_b_max) // 4) * 4)  # noqa: E501
        if m == "LQ":
            da_m, db_m = draws_a, draws_b
        else:
            da_m, d_a_raw = _run_cluster_hmc(m, d_all, y_all, c_all, seed=set_a_seed + i + 1, n_draws=n_draws)  # noqa: E501
            db_m, d_b_raw = _run_cluster_hmc(m, d_all, y_all, c_all, seed=set_b_seed + i + 1, n_draws=n_draws_b_max)  # noqa: E501
            d_a_m, d_b_m = _strip_diag(d_a_raw), _strip_diag(d_b_raw)
            per_model_diag[m] = {"set_a": d_a_m, "set_b": d_b_m}
            for dk, dv in ((diag_a, d_a_m), (diag_b, d_b_m)):
                dk["split_rhat_max"] = max(dk["split_rhat_max"], dv["split_rhat_max"])
                for mn in ("bulk_ess_min", "tail_ess_min", "ess_min", "e_bfmi_min"):
                    dk[mn] = min(dk[mn], dv[mn])
                dk["n_divergences"] += dv["n_divergences"]
        st_a_parts.append(da_m[:na_m])
        st_b_parts.append(db_m[:nb_m])
        idx_b_parts.append(np.full(nb_m, i, dtype=np.int64))
    perm_a = np.random.default_rng(set_a_seed + 99).permutation(sum(len(p) for p in st_a_parts))
    perm_b = np.random.default_rng(set_b_seed + 99).permutation(sum(len(p) for p in st_b_parts))
    stacked_a = np.concatenate(st_a_parts, axis=0)[perm_a][:n_draws]
    stacked_b = np.concatenate(st_b_parts, axis=0)[perm_b][:n_draws_b_max]
    stacked_idx_b = np.concatenate(idx_b_parts, axis=0)[perm_b][:n_draws_b_max]
    derived_ab = [float(r.alpha_gy_inv) for r in derived_recs if r.alpha_gy_inv is not None]
    return {
        "sampler_engine": f"rfie_torch_cluster_hmc_v4 (torch=={torch.__version__})",
        "likelihood": "hierarchical_experiment_clustered_sherman_morrison",
        "n_calibration_points_direct_sf": int(d_all.shape[0]),
        "n_derived_ab_excluded_from_fit": len(derived_recs),
        "derived_ab_descriptive_alpha_mean": round(float(np.mean(derived_ab)), 6) if derived_ab else None,  # noqa: E501
        "protocol_c_cellline_holdout": cl_meta,
        "site_transfer_classification": "HEURISTIC_IN_VITRO_TO_CLINICAL_ALPHA_BRIDGE_WITH_PROVISIONAL_KINETIC_PRIORS",  # noqa: E501
        "data_informed_params": ["alpha_in_vitro_shift", "tau_exp", "sigma_obs"],
        "provisional_prior_params": ["beta", "T_half_T", "T_k", "lambda_repop", "f_h", "oer_h", "rho_clon"],  # noqa: E501
        "transfer_scale_sensitivity": [0.15, 0.25, 0.40],
        "models": {m: {"uses_geff_approximation": (m != "LQ"), "elpd_proto_a": model_elpd_a[m], "elpd_proto_c_cluster": model_elpd_c[m], "elpd_proto_c_cellline": model_elpd_cl[m], "stacking_weight": round(float(w_stack[i]), 6), "stacking_ci95": list(w_cis[i])} for i, m in enumerate(_MODELS)},  # noqa: E501
        "mcmc_diagnostics": {"set_a": diag_a, "set_b": diag_b, "per_model": per_model_diag},
        "lq_posterior_summary": summarize_ab(draws_a), "stacked_posterior_summary": summarize_ab(stacked_a),  # noqa: E501
        "lq_draws_set_a": stacked_a, "lq_draws_set_b": stacked_b,
        "stacked_model_index_set_b": stacked_idx_b, "stacking_weights_vec": w_stack.tolist(), "model_names": list(_MODELS),  # noqa: E501
    }
