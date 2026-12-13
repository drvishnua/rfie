"""Vehtari et al. (2021) rank-normalized R-hat/ESS, E-BFMI, and chain-aware binary MCSE."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def _split_half_rhat(mat: np.ndarray) -> float:
    """Compute Gelman-Rubin split R-hat on [M, S] split chains."""
    m, s_n = mat.shape
    if s_n < 4 or m < 2:
        return 1.0
    c_means = np.mean(mat, axis=1)
    w_var = float(np.mean(np.var(mat, axis=1, ddof=1)))
    if w_var <= 1e-18:
        return 1.0 if float(np.var(c_means)) <= 1e-18 else 99.0
    b_var = float(s_n * np.var(c_means, ddof=1))
    var_hat = ((s_n - 1.0) / s_n) * w_var + (1.0 / s_n) * b_var
    return math.sqrt(max(var_hat / w_var, 1.0))


def _fft_autocorr_1d(x: np.ndarray) -> np.ndarray:
    """Full-lag FFT autocorrelation of a 1D chain."""
    n = int(x.shape[0])
    if n < 2:
        return np.ones(1, dtype=np.float64)
    xc = x - float(np.mean(x))
    v = float(np.dot(xc, xc))
    if v <= 1e-18:
        out = np.zeros(n, dtype=np.float64)
        out[0] = 1.0
        return out
    n_fft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=n_fft)
    acf = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n]
    return np.asarray(acf / max(v, 1e-18), dtype=np.float64)


def _geyer_ess_split(split: np.ndarray) -> float:
    """Vehtari (2021) full-lag FFT + Geyer initial monotone sequence ESS on [M, S]."""
    m, s_n = split.shape
    n_tot = float(m * s_n)
    if s_n < 4:
        return n_tot
    c_vars = np.var(split, axis=1, ddof=1)
    w_var = float(np.mean(c_vars))
    if w_var <= 1e-18:
        return n_tot
    c_means = np.mean(split, axis=1)
    b_var = float(s_n * np.var(c_means, ddof=1))
    var_hat = ((s_n - 1.0) / s_n) * w_var + (1.0 / s_n) * b_var

    acfs = np.stack([_fft_autocorr_1d(split[i]) * c_vars[i] for i in range(m)], axis=0)
    mean_acf = np.mean(acfs, axis=0)
    rho_hat = 1.0 - (w_var - mean_acf) / max(var_hat, 1e-18)
    rho_hat[0] = 1.0

    # Geyer initial positive + monotone sequence over pairs (2t, 2t+1).
    p_vals: list[float] = []
    max_pairs = s_n // 2
    for t in range(max_pairs):
        i0, i1 = 2 * t, 2 * t + 1
        if i1 >= s_n:
            break
        p_t = float(rho_hat[i0] + rho_hat[i1])
        if p_t <= 0.0:
            break
        if p_vals and p_t > p_vals[-1]:
            p_t = p_vals[-1]
        p_vals.append(p_t)
    tau_hat = max(1.0, -1.0 + 2.0 * sum(p_vals))
    return float(np.clip(n_tot / tau_hat, 1.0, n_tot))


def rank_normalize_chains(chains: np.ndarray) -> np.ndarray:
    """Blom normal-score rank transformation across [C, N] chains."""
    c, n = chains.shape
    flat = chains.reshape(-1)
    s_tot = flat.size
    ranks = stats.rankdata(flat, method="average")
    z = stats.norm.ppf((ranks - 0.375) / (s_tot + 0.25))
    return np.asarray(z.reshape(c, n), dtype=np.float64)


def compute_vehtari_split_rhat_ess(chains: np.ndarray) -> tuple[float, float, float]:
    """Return (rank_split_rhat, bulk_ess, tail_ess) on [C, N] draws (Vehtari et al. 2021)."""
    c, n = chains.shape
    half = n // 2
    if half < 4:
        return 1.0, float(c * n), float(c * n)
    trimmed = chains[:, : 2 * half]
    z_bulk = rank_normalize_chains(trimmed)
    z_tail = rank_normalize_chains(np.abs(trimmed - float(np.median(trimmed))))

    split_bulk = np.concatenate([z_bulk[:, :half], z_bulk[:, half:]], axis=0)
    split_tail = np.concatenate([z_tail[:, :half], z_tail[:, half:]], axis=0)
    rhat = max(_split_half_rhat(split_bulk), _split_half_rhat(split_tail))
    bulk_ess = _geyer_ess_split(split_bulk)

    q05, q95 = np.quantile(trimmed, [0.05, 0.95])
    ind_lo = (trimmed <= q05).astype(np.float64)
    ind_hi = (trimmed >= q95).astype(np.float64)
    split_lo = np.concatenate([ind_lo[:, :half], ind_lo[:, half:]], axis=0)
    split_hi = np.concatenate([ind_hi[:, :half], ind_hi[:, half:]], axis=0)
    tail_ess = min(_geyer_ess_split(split_lo), _geyer_ess_split(split_hi))
    return float(rhat), float(bulk_ess), float(tail_ess)


def compute_e_bfmi(energies: np.ndarray) -> float:
    """Compute minimum per-chain Energy Bayesian Fraction of Missing Information."""
    if energies.ndim != 2 or energies.shape[1] < 3:
        return 1.0
    vals: list[float] = []
    for c_i in range(energies.shape[0]):
        e = energies[c_i]
        num = float(np.sum(np.diff(e) ** 2))
        den = float(np.sum((e - float(np.mean(e))) ** 2))
        vals.append(num / den if den > 1e-18 else 1.0)
    return float(min(vals)) if vals else 1.0


def compute_chain_binary_mcse(indicators_2d: np.ndarray) -> dict[str, float]:
    """Chain-aware binary indicator ESS, MCSE, & Clopper-Pearson 95% bounds on [C, N_c]."""
    arr = np.asarray(indicators_2d, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    c, n_c = arr.shape
    n_tot = int(c * n_c)
    k_succ = int(np.sum(arr > 0.5))
    p_hat = float(k_succ / max(n_tot, 1))

    half = n_c // 2
    if 0 < k_succ < n_tot and half >= 4:
        split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)
        ess_bin = _geyer_ess_split(split)
    else:
        ess_bin = float(n_tot)

    mcse_ess = math.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / max(ess_bin, 1.0))
    n_eff = max(1.0, ess_bin)
    k_eff = p_hat * n_eff
    ci_lo = 0.0 if k_succ == 0 else float(stats.beta.ppf(0.025, k_eff, max(n_eff - k_eff + 1.0, 1e-9)))  # noqa: E501
    ci_hi = 1.0 if k_succ == n_tot else float(stats.beta.ppf(0.975, k_eff + 1.0, max(n_eff - k_eff, 1e-9)))  # noqa: E501
    if k_succ == 0:
        mcse_eff = ci_hi
    elif k_succ == n_tot:
        mcse_eff = 1.0 - ci_lo
    else:
        mcse_eff = mcse_ess
    return {
        "k_success": float(k_succ),
        "n_draws": float(n_tot),
        "p_hat": round(p_hat, 6),
        "ess_binary": round(ess_bin, 2),
        "mcse_ess": round(mcse_ess, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
        "mcse_effective": round(mcse_eff, 6),
    }


def check_convergence_gates(
    mcmc_diagnostics: dict[str, dict[str, Any]],
    set_b_results: dict[str, dict[str, Any]],
    *,
    max_rhat: float = 1.01,
    min_ess: float = 1000.0,
    max_mcse: float = 0.010,
    min_e_bfmi: float = 0.30,
) -> bool:
    """Enforce Vehtari R-hat <= 1.01, bulk/tail ESS >= 1000, 0 div, E-BFMI >= 0.3, MCSE <= 0.01."""
    for key in ("set_a", "set_b"):
        diag = mcmc_diagnostics.get(key)
        if not diag:
            return False
        if float(diag.get("split_rhat_max", 99.0)) > max_rhat:
            return False
        if float(diag.get("bulk_ess_min", diag.get("ess_min", 0.0))) < min_ess:
            return False
        if float(diag.get("tail_ess_min", diag.get("ess_min", 0.0))) < min_ess:
            return False
        if int(diag.get("n_divergences", 0)) > 0:
            return False
        if float(diag.get("e_bfmi_min", 1.0)) < min_e_bfmi:
            return False
    for res in set_b_results.values():
        for mk in ("mcse_h1b", "mcse_h1a_union"):
            val = res.get(mk)
            if val is not None and float(val) > max_mcse:
                return False
    return True
