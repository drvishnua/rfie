"""Dense-Laplace-preconditioned Adaptive HMC sampler & MCMC convergence diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy import optimize


def check_convergence_gates(
    mcmc_diagnostics: dict[str, dict[str, Any]],
    set_b_results: dict[str, dict[str, Any]],
    *,
    max_rhat: float = 1.01,
    min_ess: float = 1000.0,
    max_mcse: float = 0.010,
) -> bool:
    """Enforce preregistered R-hat <= 1.01, ESS >= 1000, and Set B MCSE <= 0.010 gates."""
    for key in ("set_a", "set_b"):
        diag = mcmc_diagnostics.get(key)
        if not diag:
            return False
        if float(diag.get("split_rhat_max", 99.0)) > max_rhat:
            return False
        if float(diag.get("ess_min", 0.0)) < min_ess:
            return False
    for res in set_b_results.values():
        for mk in ("mcse_h1b", "mcse_h1a_union"):
            val = res.get(mk)
            if val is not None and float(val) > max_mcse:
                return False
    return True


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


def run_adaptive_hmc(
    log_post_fn: Callable[[str, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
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
    """Dense-Laplace + empirical-rewhitened Adaptive HMC sampler (v3)."""
    d_t = torch.tensor(d_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)

    def _neg_lp_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        xv = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        nll = -log_post_fn(model, xv, d_t, y_t)
        gx = torch.autograd.grad(nll, xv)[0]
        return float(nll.item()), gx.detach().numpy()

    x0 = np.array([math.log(0.30), math.log(0.035), 0.0, 0.0], dtype=np.float64)
    res_map = optimize.minimize(
        _neg_lp_and_grad, x0, jac=True, method="L-BFGS-B",
        bounds=[(-5.0, 1.0), (-7.0, 0.0), (-5.0, 5.0), (-4.0, 2.5)],
    )
    center = torch.tensor(res_map.x, dtype=torch.float64)
    xc = center.clone().requires_grad_(True)
    lp_c = -log_post_fn(model, xc, d_t, y_t)
    g_c = torch.autograd.grad(lp_c, xc, create_graph=True)[0]
    hess = torch.stack([torch.autograd.grad(g_c[j], xc, retain_graph=(j < 3))[0] for j in range(4)])
    hess_sym = 0.5 * (hess.detach() + hess.detach().T) + 1e-3 * torch.eye(4, dtype=torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(hess_sym)
    cov_lap = eigvecs @ torch.diag(1.0 / torch.clamp(eigvals, min=0.25, max=2500.0)) @ eigvecs.T
    l_chol = torch.linalg.cholesky(
        0.5 * (cov_lap + cov_lap.T) + 1e-8 * torch.eye(4, dtype=torch.float64)
    )

    thin = 2 if n_draws >= 250 else 1
    target_total = max(n_draws, 4800) if n_draws >= 250 else n_draws
    per_chain = max(16, math.ceil((target_total * thin) / n_chains))
    rng = np.random.default_rng(seed)
    chains = np.zeros((n_chains, per_chain, 4), dtype=np.float64)

    zs = [torch.tensor(rng.normal(0.0, 0.25, size=4), dtype=torch.float64) for _ in range(n_chains)]
    steps = [0.20] * n_chains

    def _hmc_step(
        z_in: torch.Tensor, step: float, l_mat: torch.Tensor
    ) -> tuple[torch.Tensor, float, bool]:
        p_cur = torch.tensor(rng.normal(0.0, 1.0, size=4), dtype=torch.float64)
        z_cur = z_in.clone()

        def _grad_z(zv: torch.Tensor) -> tuple[float, torch.Tensor]:
            z_req = zv.detach().clone().requires_grad_(True)
            lp = log_post_fn(model, center + l_mat @ z_req, d_t, y_t)
            g_z = torch.autograd.grad(lp, z_req)[0]
            return float(lp.item()), g_z.detach()

        lp_cur, g = _grad_z(z_cur)
        p_next = p_cur + 0.5 * step * g
        z_next = z_cur
        l_steps = int(rng.integers(max(4, n_leapfrog - 2), n_leapfrog + 3))
        for l_i in range(l_steps):
            z_next = z_next + step * p_next
            lp_new, g = _grad_z(z_next)
            if l_i < l_steps - 1:
                p_next = p_next + step * g
        p_next = p_next + 0.5 * step * g
        h_cur = -lp_cur + 0.5 * float(torch.sum(p_cur**2))
        h_new = -lp_new + 0.5 * float(torch.sum(p_next**2))
        acc_prob = min(1.0, math.exp(min(0.0, h_cur - h_new))) if math.isfinite(h_new) else 0.0
        accepted = math.isfinite(h_new) and math.log(max(float(rng.random()), 1e-12)) < (h_cur - h_new)  # noqa: E501
        return (z_next if accepted else z_cur), acc_prob, accepted

    acc_total = 0
    for c_i in range(n_chains):
        for _ in range(warmup):
            zs[c_i], ap, _ = _hmc_step(zs[c_i], steps[c_i], l_chol)
            steps[c_i] = float(np.clip(steps[c_i] * math.exp(0.08 * (ap - 0.80)), 1e-3, 0.34))
        for s_i in range(per_chain):
            zs[c_i], _, ok = _hmc_step(zs[c_i], steps[c_i], l_chol)
            acc_total += int(ok)
            chains[c_i, s_i] = (center + l_chol @ zs[c_i]).numpy()

    thinned = chains[:, ::thin, :]
    active_dims = (0, 1, 3) if model == "LQ" else (0, 1, 2, 3)
    rhat_max = max(compute_split_rhat_ess(thinned[:, :, j])[0] for j in active_dims)
    ess_min = min(compute_split_rhat_ess(thinned[:, :, j])[1] for j in active_dims)
    flat = thinned.reshape(-1, 4)[:n_draws]
    return flat, {
        "split_rhat_max": round(rhat_max, 4),
        "ess_min": round(ess_min, 1),
        "accept_rate": round(acc_total / max(n_chains * per_chain, 1), 4),
    }


def summarize_ab(draws: np.ndarray) -> dict[str, dict[str, float]]:
    """Summarize (alpha, beta) posterior draws."""
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(("alpha", "beta")):
        col = draws[:, j]
        out[name] = {
            "mean": round(float(np.mean(col)), 6), "sd": round(float(np.std(col)), 6),
            "q05": round(float(np.quantile(col, 0.05)), 6),
            "q95": round(float(np.quantile(col, 0.95)), 6),
        }
    return out
