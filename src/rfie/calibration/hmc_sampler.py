"""Dense-Laplace-preconditioned Adaptive HMC sampler with Vehtari (2021) diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy import optimize

from rfie.calibration.hmc_diagnostics import (
    check_convergence_gates,
    compute_chain_binary_mcse,
    compute_e_bfmi,
    compute_vehtari_split_rhat_ess,
)

__all__ = [
    "check_convergence_gates",
    "compute_binary_mcse",
    "compute_chain_binary_mcse",
    "compute_split_rhat_ess",
    "run_adaptive_hmc",
    "summarize_ab",
]


def compute_split_rhat_ess(chains: np.ndarray) -> tuple[float, float]:
    """Backward-compatible wrapper returning (rank_split_rhat, bulk_ess)."""
    rhat, bulk_ess, _ = compute_vehtari_split_rhat_ess(chains)
    return rhat, bulk_ess


def compute_binary_mcse(indicators: np.ndarray, ess: float | None = None) -> float:
    """Compute binary MCSE (preferring chain-aware compute_chain_binary_mcse for 2D chains)."""
    arr = np.asarray(indicators, dtype=np.float64)
    if arr.ndim == 2:
        return float(compute_chain_binary_mcse(arr)["mcse_ess"])
    p = float(np.mean(arr))
    n_eff = float(ess) if ess is not None else float(arr.size)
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
    warmup: int = 160,
    n_leapfrog: int = 8,
    x0: np.ndarray | None = None,
    bounds: list[tuple[float, float]] | None = None,
    active_dims: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Dense-Laplace + Nesterov dual-averaging HMC with balanced 4-chain interleaving."""
    d_t = torch.tensor(d_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)
    x_init = (
        np.array([math.log(0.30), math.log(0.035), 0.0, -0.5, -1.0], dtype=np.float64)
        if x0 is None else np.asarray(x0, dtype=np.float64)
    )
    dim = int(x_init.shape[0])
    bnds = bounds or [(-5.0, 1.0), (-7.0, 0.0), (-5.0, 5.0), (-5.0, 2.5), (-6.0, 2.0)][:dim]

    def _neg_lp_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        xv = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        nll = -log_post_fn(model, xv, d_t, y_t)
        gx = torch.autograd.grad(nll, xv)[0]
        return float(nll.item()), gx.detach().numpy()

    res_map = optimize.minimize(_neg_lp_and_grad, x_init, jac=True, method="L-BFGS-B", bounds=bnds)
    map_ok = bool(res_map.success)
    map_x = np.asarray(res_map.x, dtype=np.float64)
    if not map_ok:
        res_nm = optimize.minimize(
            lambda x: _neg_lp_and_grad(x)[0], map_x, method="Nelder-Mead",
            options={"maxiter": 400},
        )
        if bool(res_nm.success) and np.all(np.isfinite(res_nm.x)):
            map_x = np.asarray(res_nm.x, dtype=np.float64)
            map_ok = True
    if not np.all(np.isfinite(map_x)):
        raise RuntimeError(f"MAP optimization produced non-finite parameters for {model}")

    center = torch.tensor(map_x, dtype=torch.float64)
    xc = center.clone().requires_grad_(True)
    lp_c = -log_post_fn(model, xc, d_t, y_t)
    g_c = torch.autograd.grad(lp_c, xc, create_graph=True)[0]
    hess = torch.stack([
        torch.autograd.grad(g_c[j], xc, retain_graph=(j < dim - 1))[0] for j in range(dim)
    ])
    jitter = 1e-3
    hess_sym = 0.5 * (hess.detach() + hess.detach().T) + jitter * torch.eye(dim, dtype=torch.float64)  # noqa: E501
    eigvals, eigvecs = torch.linalg.eigh(hess_sym)
    min_eig = float(eigvals.min().item())
    max_eig = float(eigvals.max().item())
    h_cond = max_eig / max(min_eig, 1e-12)
    cov_lap = eigvecs @ torch.diag(1.0 / torch.clamp(eigvals, min=0.25, max=2500.0)) @ eigvecs.T
    l_chol = torch.linalg.cholesky(
        0.5 * (cov_lap + cov_lap.T) + 1e-8 * torch.eye(dim, dtype=torch.float64)
    )

    thin = 2 if n_draws >= 250 else 1
    target_total = max(n_draws, 4800) if n_draws >= 250 else n_draws
    per_chain_kept = max(16, math.ceil(target_total / n_chains))
    per_chain_raw = per_chain_kept * thin
    rng = np.random.default_rng(seed)
    chains = np.zeros((n_chains, per_chain_raw, dim), dtype=np.float64)
    energies = np.zeros((n_chains, per_chain_kept), dtype=np.float64)
    zs = [torch.tensor(rng.normal(0.0, 0.25, size=dim), dtype=torch.float64) for _ in range(n_chains)]  # noqa: E501

    def _hmc_step(
        z_in: torch.Tensor, step: float
    ) -> tuple[torch.Tensor, float, bool, float, bool]:
        p_cur = torch.tensor(rng.normal(0.0, 1.0, size=dim), dtype=torch.float64)
        z_cur = z_in.clone()

        def _grad_z(zv: torch.Tensor) -> tuple[float, torch.Tensor]:
            z_req = zv.detach().clone().requires_grad_(True)
            lp = log_post_fn(model, center + l_chol @ z_req, d_t, y_t)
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
        div = (not math.isfinite(h_new)) or ((h_new - h_cur) > 1000.0)
        acc_prob = 0.0 if div else min(1.0, math.exp(min(0.0, h_cur - h_new)))
        accepted = (not div) and math.log(max(float(rng.random()), 1e-12)) < (h_cur - h_new)
        z_out = z_next if accepted else z_cur
        e_out = h_new if accepted else h_cur
        return z_out, acc_prob, accepted, e_out, div

    acc_total = 0
    n_div = 0
    step_finals: list[float] = []
    for c_i in range(n_chains):
        # Nesterov dual averaging targeting delta = 0.80
        step0 = 0.20
        mu = math.log(10.0 * step0)
        log_step_bar = math.log(step0)
        h_bar = 0.0
        gamma, t0_da, kappa = 0.05, 10.0, 0.75
        step = step0
        for m_i in range(1, warmup + 1):
            zs[c_i], ap, _, _, _ = _hmc_step(zs[c_i], step)
            w_m = 1.0 / (m_i + t0_da)
            h_bar = (1.0 - w_m) * h_bar + w_m * (0.80 - ap)
            log_step = mu - (math.sqrt(m_i) / gamma) * h_bar
            m_pow = m_i ** (-kappa)
            log_step_bar = m_pow * log_step + (1.0 - m_pow) * log_step_bar
            step = float(np.clip(math.exp(log_step), 1e-3, 0.50))
        step_final = float(np.clip(math.exp(log_step_bar), 1e-3, 0.50))
        step_finals.append(step_final)
        for s_i in range(per_chain_raw):
            zs[c_i], _, ok, e_out, div = _hmc_step(zs[c_i], step_final)
            acc_total += int(ok)
            n_div += int(div)
            chains[c_i, s_i] = (center + l_chol @ zs[c_i]).numpy()
            if s_i % thin == 0 and (s_i // thin) < per_chain_kept:
                energies[c_i, s_i // thin] = e_out

    thinned = chains[:, ::thin, :]
    n_take_c = min(per_chain_kept, max(1, math.ceil(n_draws / n_chains)))
    used_chains = thinned[:, -n_take_c:, :]
    dims = active_dims or ((0, 1, 3, 4) if (model == "LQ" and dim >= 5) else tuple(range(dim)))
    vehtari = [compute_vehtari_split_rhat_ess(used_chains[:, :, j]) for j in dims]
    rhat_max = max(v[0] for v in vehtari)
    bulk_ess_min = min(v[1] for v in vehtari)
    tail_ess_min = min(v[2] for v in vehtari)
    e_bfmi_min = compute_e_bfmi(energies[:, -n_take_c:])

    flat = used_chains.transpose(1, 0, 2).reshape(-1, dim)[:n_draws]
    chain_ids = np.tile(np.arange(n_chains, dtype=np.int64), n_take_c)[:n_draws]
    return flat, {
        "map_optimizer_success": map_ok,
        "hessian_min_eig": round(min_eig, 6),
        "hessian_cond": round(h_cond, 2),
        "hessian_jitter": jitter,
        "step_size_mean": round(float(np.mean(step_finals)), 6),
        "split_rhat_max": round(rhat_max, 4),
        "bulk_ess_min": round(bulk_ess_min, 1),
        "tail_ess_min": round(tail_ess_min, 1),
        "ess_min": round(min(bulk_ess_min, tail_ess_min), 1),
        "n_divergences": int(n_div),
        "e_bfmi_min": round(e_bfmi_min, 4),
        "accept_rate": round(acc_total / max(n_chains * per_chain_raw, 1), 4),
        "chain_ids": chain_ids,
        "chains_3d": used_chains,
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
