"""GPU-batched Saltelli-Jansen Sobol & Morris global sensitivity (Phase 5)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy.stats import norm, qmc, spearmanr

from rfie.calibration.posterior_eval_cuda import evaluate_oar_and_ott_once
from rfie.config import MANIFEST_DIR
from rfie.physics.ntcp_cuda import (
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
)
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import SiteKineticsParams, load_site_kinetics_dict
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.search.tier2_init import ScheduleGenome, pack_genomes_padded, standard_clinical_genome
from rfie.stats.copula import load_ntcp_registry_specs as load_copula_specs

PARAM_NAMES: tuple[str, ...] = (
    "alpha_s", "beta_s", "T_half_T", "T_k", "lambda_repop", "f_h", "oer_h", "rho_clon"
)
JOINT_PARAM_NAMES: tuple[str, ...] = (*PARAM_NAMES, "oar_td50_mult_z", "oar_t_half_z")


def compute_sobol_jansen(
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_ab: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026609,
) -> dict[str, Any]:
    """Compute exact Saltelli-Jansen S_i and S_Ti with vectorized bootstrap 95% CIs."""
    n, d = y_ab.shape
    y_all = np.concatenate([y_a, y_b])
    var_y = max(float(np.var(y_all, ddof=1)), 1e-18)
    s_i = (var_y - 0.5 * np.mean((y_b[:, None] - y_ab) ** 2, axis=0)) / var_y
    s_ti = (0.5 * np.mean((y_a[:, None] - y_ab) ** 2, axis=0)) / var_y

    rng = np.random.default_rng(seed)
    boot_si = np.zeros((n_boot, d), dtype=np.float64)
    boot_sti = np.zeros((n_boot, d), dtype=np.float64)
    for b0 in range(0, n_boot, 500):
        b1 = min(n_boot, b0 + 500)
        idx = rng.integers(0, n, size=(b1 - b0, n))
        yb_a, yb_b, yb_ab = y_a[idx], y_b[idx], y_ab[idx, :]
        vb = np.maximum(np.var(np.concatenate([yb_a, yb_b], axis=1), axis=1, ddof=1), 1e-18)[:, None]  # noqa: E501
        boot_si[b0:b1] = (vb - 0.5 * np.mean((yb_b[:, :, None] - yb_ab) ** 2, axis=1)) / vb
        boot_sti[b0:b1] = (0.5 * np.mean((yb_a[:, :, None] - yb_ab) ** 2, axis=1)) / vb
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
) -> dict[str, Any]:
    """Compute randomized-direction Morris (p=6, delta=0.6) elementary effects."""
    d = bounds.shape[0]
    rng = np.random.default_rng(seed)
    delta = n_levels / (2.0 * (n_levels - 1.0))
    pts: list[np.ndarray] = []
    steps_signed: list[list[float]] = []
    pos_cnt, tot_cnt = 0, 0
    for _ in range(r_traj):
        cur = np.asarray(rng.integers(0, n_levels, size=d), dtype=np.float64) / float(n_levels - 1)
        pts.append(cur.copy())
        perm = rng.permutation(d)
        s_row = [0.0] * d
        for j in perm:
            step = delta if cur[j] <= 0.4 + 1e-12 else -delta
            cur[j] = float(np.clip(cur[j] + step, 0.0, 1.0))
            pts.append(cur.copy())
            s_row[j] = step
            pos_cnt += int(step > 0.0)
            tot_cnt += 1
        steps_signed.append(s_row)

    u_mat = np.asarray(pts, dtype=np.float64)
    x_mat = bounds[:, 0][None, :] + u_mat * (bounds[:, 1] - bounds[:, 0])[None, :]
    y_all = fn(x_mat)
    ees = np.zeros((r_traj, d), dtype=np.float64)
    for r in range(r_traj):
        base = r * (d + 1)
        for k in range(d):
            dx = u_mat[base + k + 1] - u_mat[base + k]
            j = int(np.argmax(np.abs(dx)))
            ees[r, j] = (y_all[base + k + 1] - y_all[base + k]) / float(dx[j])
    return {
        "design": "RANDOMIZED_DIRECTION_MORRIS_P6_DELTA06",
        "pos_step_frac": round(pos_cnt / max(tot_cnt, 1), 6),
        "pos_step_frac_meaning": "DESIGN_STEP_DIRECTION_BALANCE_NOT_EFFECT_DIRECTION",
        "mu": [round(float(x), 6) for x in np.mean(ees, axis=0)],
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


def _eval_batch_ode_2arm(
    x_mat: np.ndarray,
    kin: SiteKineticsParams,
    d_t: torch.Tensor,
    t_t: torch.Tensor,
    dr_t: torch.Tensor,
    m_t: torch.Tensor,
    dev: torch.device,
    chunk_size: int = 16384,
) -> np.ndarray:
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
    return tcp_out


def _eval_batch_ode(
    x_mat: np.ndarray, kin: SiteKineticsParams, d_t: torch.Tensor, t_t: torch.Tensor,
    dr_t: torch.Tensor, m_t: torch.Tensor, surv_prod: np.ndarray, dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    tcp_out = _eval_batch_ode_2arm(x_mat, kin, d_t, t_t, dr_t, m_t, dev)
    return tcp_out[:, 1] * float(surv_prod[1]) - tcp_out[:, 0] * float(surv_prod[0]), tcp_out[:, 1]


def _eval_joint_oar_surv(
    cid: str,
    d_t: torch.Tensor,
    t_t: torch.Tensor,
    dr_t: torch.Tensor,
    m_t: torch.Tensor,
    z_td50: np.ndarray,
    z_th: np.ndarray,
    cohort: OpenKbpHnsccCohort | None,
    dev: torch.device,
) -> np.ndarray:
    """Evaluate joint OAR survival [N, 2] for (S_std, best_h1a) under (z_td50, z_th)."""
    n = int(z_td50.shape[0])
    site_id = CONFIG_SITE_MAP[cid]
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    cop_map = {
        (sp["site_id"], sp["organ_id"]): sp
        for sp in load_copula_specs(MANIFEST_DIR / "clinical_ntcp_registry.csv")
    }
    tb = None if cid == "1A_HNSCC_Pure" else load_tier_b_dvhs("Moderate_Sparing")
    oids = list(_OPENKBP_OARS) if "HNSCC" in cid else [o for o, _ in _TIER_B_MAP[cid]]
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
    zt_t = torch.tensor(z_td50, dtype=torch.float64, device=dev)
    zh_t = torch.tensor(z_th, dtype=torch.float64, device=dev)
    surv_out = np.ones((n, 2), dtype=np.float64)

    for s_idx in (0, 1):
        d_s = d_t[s_idx : s_idx + 1].expand(n, -1)
        t_s = t_t[s_idx : s_idx + 1].expand(n, -1)
        dr_s = dr_t[s_idx : s_idx + 1].expand(n, -1)
        m_s = m_t[s_idx : s_idx + 1].expand(n, -1)
        dtot_s = d_tot[s_idx : s_idx + 1]
        for idx_o, oid in enumerate(oids):
            sp = specs[(site_id, oid)]
            if sp.model_family != "LKB":
                continue
            assert sp.td50_gy and sp.m_val and sp.n_val
            csp = cop_map[(site_id, oid)]
            th_sd = float(csp["t_half_sigma_ln"])
            td_sd = float(csp["p0_sd"])
            th_v = torch.clamp(sp.t_half_o_h * torch.exp(th_sd * zh_t), 0.1, 24.0)
            td_v = torch.clamp(sp.td50_gy + td_sd * zt_t, float(csp["p0_tmin"]), float(csp["p0_tmax"]))  # noqa: E501
            q_v = markov_lea_catcheside_cuda(d_s, t_s, dr_s, th_v, mask=m_s, _validated=True).q_eff_total  # noqa: E501
            if "HNSCC" in cid:
                assert cohort is not None
                nt, _, _ = eval_lkb_from_qeff_cuda(
                    dtot_s.view(1, 1, 1).expand(n, 1, 1), q_v.view(n, 1),
                    cohort.s_by_oar[oid].to(dev).unsqueeze(0),
                    cohort.v_by_oar[oid].to(dev).unsqueeze(0),
                    td_v, sp.m_val, sp.n_val, sp.rho_o_gy,
                )
                nt_np = nt.mean(dim=1).cpu().numpy()
            else:
                assert tb is not None
                tb_k = _TIER_B_MAP[cid][idx_o][1]
                nt, _, _ = eval_lkb_from_qeff_cuda(
                    dtot_s.view(1, 1).expand(n, 1), q_v,
                    torch.tensor(tb[tb_k]["s_Ok"], dtype=torch.float64, device=dev),
                    torch.tensor(tb[tb_k]["v_Ok"], dtype=torch.float64, device=dev),
                    td_v, sp.m_val, sp.n_val, sp.rho_o_gy,
                )
                nt_np = nt.cpu().numpy()
            surv_out[:, s_idx] *= (1.0 - nt_np)
    return surv_out


@torch.inference_mode()
def run_4site_global_sensitivity(
    ol_genomes: dict[str, ScheduleGenome],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    n_sobol: int = 512,
    r_morris: int = 40,
    n_boot: int = 2000,
    sobol_seed: int = 2026601,
    morris_seed: int = 2026602,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Sobol (8-param fixed-OAR + 10-param joint) & Morris global sensitivity on GPU."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    kin_map = load_site_kinetics_dict()
    out: dict[str, Any] = {
        "parameters": list(PARAM_NAMES),
        "joint_parameters": list(JOINT_PARAM_NAMES),
        "sites": {},
    }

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
        d, dj = len(PARAM_NAMES), len(JOINT_PARAM_NAMES)

        # 8-param Saltelli matrix (tumour-only at fixed nominal OAR survival)
        u_ab = qmc.Sobol(d=2 * d, scramble=True, seed=sobol_seed).random(n_sobol)
        lo, hi = bounds[:, 0], bounds[:, 1]
        x_a, x_b = lo + u_ab[:, :d] * (hi - lo), lo + u_ab[:, d:] * (hi - lo)
        x_blocks = [x_a, x_b] + [
            np.where(np.arange(d)[None, :] == j, x_b, x_a) for j in range(d)
        ]
        x_all = np.concatenate(x_blocks, axis=0)
        d_pp_all, tcp_all = _eval_batch_ode(x_all, kin, d_t, t_t, dr_t, m_t, surv_prod, dev)
        ya_dp, yb_dp = d_pp_all[:n_sobol], d_pp_all[n_sobol : 2 * n_sobol]
        yab_dp = d_pp_all[2 * n_sobol :].reshape(d, n_sobol).T
        ya_tc, yb_tc = tcp_all[:n_sobol], tcp_all[n_sobol : 2 * n_sobol]
        yab_tc = tcp_all[2 * n_sobol :].reshape(d, n_sobol).T
        sobol_fixed = compute_sobol_jansen(ya_dp, yb_dp, yab_dp, n_boot=n_boot)
        sobol_fixed["estimand"] = "TUMOUR_KINETIC_CONTRIBUTION_AT_FIXED_NOMINAL_OAR_SURVIVAL"

        # 10-param Saltelli matrix (joint tumour + OAR uncertainty)
        uj = qmc.Sobol(d=2 * dj, scramble=True, seed=sobol_seed + 100).random(n_sobol)
        uj_a, uj_b = uj[:, :dj], uj[:, dj:]
        uj_blocks = [uj_a, uj_b] + [
            np.where(np.arange(dj)[None, :] == j, uj_b, uj_a) for j in range(dj)
        ]
        uj_all = np.concatenate(uj_blocks, axis=0)
        xj_tum = lo + uj_all[:, :d] * (hi - lo)
        z_td50 = norm.ppf(np.clip(uj_all[:, 8], 1e-3, 1.0 - 1e-3))
        z_th = norm.ppf(np.clip(uj_all[:, 9], 1e-3, 1.0 - 1e-3))
        tcp_j = _eval_batch_ode_2arm(xj_tum, kin, d_t, t_t, dr_t, m_t, dev)
        surv_j = _eval_joint_oar_surv(cid, d_t, t_t, dr_t, m_t, z_td50, z_th, cohort if "HNSCC" in cid else None, dev)  # noqa: E501
        dpp_j = tcp_j[:, 1] * surv_j[:, 1] - tcp_j[:, 0] * surv_j[:, 0]
        sobol_joint = compute_sobol_jansen(
            dpp_j[:n_sobol], dpp_j[n_sobol : 2 * n_sobol], dpp_j[2 * n_sobol :].reshape(dj, n_sobol).T, n_boot=n_boot,  # noqa: E501
        )
        sobol_joint["estimand"] = "JOINT_TUMOUR_AND_OAR_DELTA_P_PLUS_INDEP"
        sobol_joint["oar_uncertainty_source"] = "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR"

        def _morris_fn(xm: np.ndarray, k: SiteKineticsParams = kin, d0: torch.Tensor = d_t, t0: torch.Tensor = t_t, dr0: torch.Tensor = dr_t, m0: torch.Tensor = m_t, sp0: np.ndarray = surv_prod) -> np.ndarray:  # noqa: E501
            return _eval_batch_ode(xm, k, d0, t0, dr0, m0, sp0, dev)[0]

        morris_dp = compute_morris_ee(_morris_fn, bounds, r_traj=r_morris, seed=morris_seed)
        sp_rho = float(spearmanr(morris_dp["mu_star"], sobol_fixed["S_Ti"]).statistic)
        out["sites"][cid] = {
            "n_sobol_base": n_sobol, "n_boot": n_boot, "n_sobol_total_evals": int(x_all.shape[0]),
            "n_sobol_joint_total_evals": int(uj_all.shape[0]),
            "sobol_delta_p_plus": sobol_fixed,
            "sobol_tumour_conditional_fixed_oar": sobol_fixed,
            "sobol_joint_tumour_plus_oar": sobol_joint,
            "sobol_tcp_eot": compute_sobol_jansen(ya_tc, yb_tc, yab_tc, n_boot=n_boot),
            "morris_delta_p_plus": morris_dp,
            "morris_sobol_spearman_rho": 0.0 if math.isnan(sp_rho) else round(sp_rho, 6),
        }
    return out
