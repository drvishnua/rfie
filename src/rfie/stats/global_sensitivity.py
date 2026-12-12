"""GPU-batched Saltelli-Jansen Sobol & Morris global sensitivity (Phase 5)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

from rfie.calibration.posterior_eval_cuda import evaluate_oar_and_ott_once
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.tumor_ode_cuda import SiteKineticsParams, load_site_kinetics_dict
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.search.tier2_init import ScheduleGenome, pack_genomes_padded, standard_clinical_genome

PARAM_NAMES: tuple[str, ...] = (
    "alpha_s", "beta_s", "T_half_T", "T_k", "lambda_repop", "f_h", "oer_h", "rho_clon"
)


def compute_sobol_jansen(
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_ab: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 2026609,
) -> dict[str, Any]:
    """Compute exact Saltelli-Jansen S_i and S_Ti with bootstrap 95% CIs."""
    n, d = y_ab.shape
    y_all = np.concatenate([y_a, y_b])
    var_y = max(float(np.var(y_all, ddof=1)), 1e-18)
    s_i = np.zeros(d, dtype=np.float64)
    s_ti = np.zeros(d, dtype=np.float64)
    for j in range(d):
        s_i[j] = (var_y - 0.5 * float(np.mean((y_b - y_ab[:, j]) ** 2))) / var_y
        s_ti[j] = (0.5 * float(np.mean((y_a - y_ab[:, j]) ** 2))) / var_y

    rng = np.random.default_rng(seed)
    boot_si = np.zeros((n_boot, d), dtype=np.float64)
    boot_sti = np.zeros((n_boot, d), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb_a, yb_b = y_a[idx], y_b[idx]
        vb = max(float(np.var(np.concatenate([yb_a, yb_b]), ddof=1)), 1e-18)
        for j in range(d):
            yb_ab = y_ab[idx, j]
            boot_si[b, j] = (vb - 0.5 * float(np.mean((yb_b - yb_ab) ** 2))) / vb
            boot_sti[b, j] = (0.5 * float(np.mean((yb_a - yb_ab) ** 2))) / vb
    return {
        "S_i": [round(float(x), 6) for x in s_i],
        "S_Ti": [round(float(x), 6) for x in s_ti],
        "S_i_ci95": [[round(float(np.quantile(boot_si[:, j], 0.025)), 6),
                      round(float(np.quantile(boot_si[:, j], 0.975)), 6)] for j in range(d)],
        "S_Ti_ci95": [[round(float(np.quantile(boot_sti[:, j], 0.025)), 6),
                       round(float(np.quantile(boot_sti[:, j], 0.975)), 6)] for j in range(d)],
    }


def compute_morris_ee(
    fn: Callable[[np.ndarray], np.ndarray],
    bounds: np.ndarray,
    *,
    r_traj: int = 40,
    n_levels: int = 6,
    seed: int = 2026602,
) -> dict[str, list[float]]:
    """Compute Morris elementary effects (mu_star, sigma) over [D, 2] parameter bounds."""
    d = bounds.shape[0]
    rng = np.random.default_rng(seed)
    delta = n_levels / (2.0 * (n_levels - 1.0))
    pts: list[np.ndarray] = []
    signs: list[list[float]] = []
    for _ in range(r_traj):
        x0 = rng.integers(0, n_levels - 1, size=d) / (n_levels - 1.0)
        x = np.clip(x0, 0.0, 1.0 - delta)
        cur = x.copy()
        pts.append(cur.copy())
        perm = rng.permutation(d)
        s_row = [0.0] * d
        for j in perm:
            step = delta if cur[j] + delta <= 1.0 + 1e-12 else -delta
            cur[j] = float(np.clip(cur[j] + step, 0.0, 1.0))
            pts.append(cur.copy())
            s_row[j] = step
        signs.append(s_row)

    u_mat = np.asarray(pts, dtype=np.float64)
    x_mat = bounds[:, 0][None, :] + u_mat * (bounds[:, 1] - bounds[:, 0])[None, :]
    y_all = fn(x_mat)
    ees = np.zeros((r_traj, d), dtype=np.float64)
    for r in range(r_traj):
        base = r * (d + 1)
        # Reconstruct exact step order from diffs
        for k in range(d):
            dx = u_mat[base + k + 1] - u_mat[base + k]
            j = int(np.argmax(np.abs(dx)))
            ees[r, j] = (y_all[base + k + 1] - y_all[base + k]) / float(dx[j])
    return {
        "mu_star": [round(float(x), 6) for x in np.mean(np.abs(ees), axis=0)],
        "sigma": [round(float(x), 6) for x in np.std(ees, axis=0, ddof=1)],
    }


def _site_param_bounds(kin: SiteKineticsParams) -> np.ndarray:
    a0 = kin.alpha_s
    b0 = a0 / max(kin.rho_t_gy, 1.0)
    lam0 = math.log(2.0) / max(kin.t_eff_h, 48.0)
    return np.array([
        [max(0.08, 0.70 * a0), min(0.65, 1.30 * a0)],
        [max(0.005, 0.65 * b0), min(0.15, 1.35 * b0)],
        [max(0.25, 0.50 * kin.t_half_t_h), min(3.0, 1.50 * kin.t_half_t_h)],
        [max(168.0, 0.70 * kin.t_k_h), min(1344.0, 1.30 * kin.t_k_h)],
        [max(math.log(2.0) / 720.0, 0.70 * lam0), min(math.log(2.0) / 48.0, 1.30 * lam0)],
        [0.05, 0.45],
        [max(2.0, 0.85 * kin.oer_alpha), min(3.2, 1.15 * kin.oer_alpha)],
        [5.0, 7.0],  # log10(rho_clon)
    ], dtype=np.float64)


def _eval_batch_ode(
    x_mat: np.ndarray,
    kin: SiteKineticsParams,
    d_t: torch.Tensor,
    t_t: torch.Tensor,
    dr_t: torch.Tensor,
    m_t: torch.Tensor,
    surv_prod: np.ndarray,
    dev: torch.device,
    chunk_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate [N, 2] schedules (0=S_std, 1=best_h1a) across x_mat [N, 8] on GPU."""
    n = x_mat.shape[0]
    a_s = torch.tensor(x_mat[:, 0], dtype=torch.float64, device=dev)
    rho_t = torch.clamp(a_s / torch.clamp(torch.tensor(x_mat[:, 1], dtype=torch.float64, device=dev), min=1e-4), 1.0, 15.0)  # noqa: E501
    th_t = torch.tensor(x_mat[:, 2], dtype=torch.float64, device=dev)
    tk_t = torch.tensor(x_mat[:, 3], dtype=torch.float64, device=dev)
    teff_t = torch.clamp(math.log(2.0) / torch.tensor(x_mat[:, 4], dtype=torch.float64, device=dev), 48.0, 720.0)  # noqa: E501
    fh_t = torch.tensor(x_mat[:, 5], dtype=torch.float64, device=dev)
    rem = 1.0 - fh_t
    fs_frac = kin.f_s0 / max(kin.f_s0 + kin.f_r0, 1e-6)
    fs_t = rem * fs_frac
    fr_t = rem * (1.0 - fs_frac)
    oa_t = torch.tensor(x_mat[:, 6], dtype=torch.float64, device=dev)
    ob_t = oa_t * (kin.oer_beta / max(kin.oer_alpha, 1.0))
    n0_t = torch.clamp((10.0 ** torch.tensor(x_mat[:, 7], dtype=torch.float64, device=dev)) * kin.v0_cc, 1e6, 1e9)  # noqa: E501

    tcp_out = np.zeros((n, 2), dtype=np.float64)
    for s_idx in (0, 1):
        idx_t = torch.full((n,), s_idx, dtype=torch.long, device=dev)
        for p0 in range(0, n, chunk_size):
            p1 = min(n, p0 + chunk_size)
            ode = simulate_tumor_ode_batched_params_cuda(
                d_t, t_t, dr_t, m_t, idx_t[p0:p1], kin,
                n0=n0_t[p0:p1], alpha_s=a_s[p0:p1], rho_t_gy=rho_t[p0:p1],
                t_k_h=tk_t[p0:p1], t_eff_h=teff_t[p0:p1], t_half_t_h=th_t[p0:p1],
                oer_alpha=oa_t[p0:p1], oer_beta=ob_t[p0:p1],
                f_s0=fs_t[p0:p1], f_r0=fr_t[p0:p1], f_h0=fh_t[p0:p1], dt_sub=0.25,
            )
            tcp_out[p0:p1, s_idx] = ode.tcp_eot.cpu().numpy()
    d_pplus = tcp_out[:, 1] * float(surv_prod[1]) - tcp_out[:, 0] * float(surv_prod[0])
    return d_pplus, tcp_out[:, 1]


@torch.inference_mode()
def run_4site_global_sensitivity(
    ol_genomes: dict[str, ScheduleGenome],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    n_sobol: int = 512,
    r_morris: int = 40,
    sobol_seed: int = 2026601,
    morris_seed: int = 2026602,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Sobol + Morris global sensitivity across 1A, 2A, 3, and 4 on GPU."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    kin_map = load_site_kinetics_dict()
    out: dict[str, Any] = {"parameters": list(PARAM_NAMES), "sites": {}}

    for cid in ("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"):
        site_id = CONFIG_SITE_MAP[cid]
        kin = kin_map[site_id]
        g_std = standard_clinical_genome(cid)
        g_ol = ol_genomes[cid]
        oar_res = evaluate_oar_and_ott_once(
            cid, [g_std, g_ol], cohort=cohort if "HNSCC" in cid else None, device=dev
        )
        dp, tp, drp, mp = pack_genomes_padded([g_std, g_ol])
        d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
        t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
        dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
        m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
        surv_prod = oar_res["surv_prod"]
        bounds = _site_param_bounds(kin)
        d = len(PARAM_NAMES)

        # Saltelli matrix: A, B, AB_0..AB_{D-1}
        eng = qmc.Sobol(d=2 * d, scramble=True, seed=sobol_seed)
        u_ab = eng.random(n_sobol)
        u_a, u_b = u_ab[:, :d], u_ab[:, d:]
        lo, hi = bounds[:, 0], bounds[:, 1]
        x_a = lo + u_a * (hi - lo)
        x_b = lo + u_b * (hi - lo)
        x_blocks = [x_a, x_b]
        for j in range(d):
            x_j = x_a.copy()
            x_j[:, j] = x_b[:, j]
            x_blocks.append(x_j)
        x_all = np.concatenate(x_blocks, axis=0)
        d_pp_all, tcp_all = _eval_batch_ode(x_all, kin, d_t, t_t, dr_t, m_t, surv_prod, dev)

        ya_dp, yb_dp = d_pp_all[:n_sobol], d_pp_all[n_sobol : 2 * n_sobol]
        yab_dp = d_pp_all[2 * n_sobol :].reshape(d, n_sobol).T
        ya_tc, yb_tc = tcp_all[:n_sobol], tcp_all[n_sobol : 2 * n_sobol]
        yab_tc = tcp_all[2 * n_sobol :].reshape(d, n_sobol).T

        def _morris_fn(xm: np.ndarray, k: SiteKineticsParams = kin, d0: torch.Tensor = d_t, t0: torch.Tensor = t_t, dr0: torch.Tensor = dr_t, m0: torch.Tensor = m_t, sp0: np.ndarray = surv_prod) -> np.ndarray:  # noqa: E501
            return _eval_batch_ode(xm, k, d0, t0, dr0, m0, sp0, dev)[0]

        morris_dp = compute_morris_ee(_morris_fn, bounds, r_traj=r_morris, seed=morris_seed)
        out["sites"][cid] = {
            "n_sobol_base": n_sobol,
            "n_sobol_total_evals": int(x_all.shape[0]),
            "sobol_delta_p_plus": compute_sobol_jansen(ya_dp, yb_dp, yab_dp),
            "sobol_tcp_eot": compute_sobol_jansen(ya_tc, yb_tc, yab_tc),
            "morris_delta_p_plus": morris_dp,
        }
    return out
