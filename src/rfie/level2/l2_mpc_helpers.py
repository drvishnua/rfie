"""Shared helpers for Level 2 GPU blind adaptive MPC (zero oracle leakage).

Includes sub-millisecond rounding guard for legacy JSON schedules, single-owner OAR
evaluation, paired virtual cohort construction, and posterior-weighted remaining-horizon
E[TCP] lookahead using simulate_tumor_ode_lookahead_tcp_cuda.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from rfie.calibration.bayesian_models import sample_site_posterior_draws
from rfie.level2.l2_cohorts import L2Cohort
from rfie.level2.l2_physics_core import EDIC_G4_THRESHOLD_GY, JIN_BODY_VOLUME_CC
from rfie.physics.immune_extension import blood_fraction_factor
from rfie.physics.ntcp_cuda import (
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
)
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import SiteKineticsParams
from rfie.physics.tumor_ode_lookahead_cuda import simulate_tumor_ode_lookahead_tcp_cuda
from rfie.simulation.mpc_particle_controller import MpcSimulationResult
from rfie.simulation.mpc_virtual_patients import PairedVirtualCohort, correlated_copula_uniforms
from rfie.stats.copula import sample_inner_patient_susceptibility


def check_l2_edic_ceiling(
    n_fx: int, d_tot: float, mld_r: float, mhd_r: float, mbd_r: float, bvol_cc: float, edic_std: float  # noqa: E501
) -> tuple[bool, float, float]:
    """Require candidate projected EDIC_itdv <= max(4.0 Gy, EDIC_std_p)."""
    fb = blood_fraction_factor(n_fx)
    ed = (
        0.12 * (mld_r * d_tot)
        + 0.08 * (mhd_r * d_tot)
        + fb * ((mbd_r * d_tot) * bvol_cc / JIN_BODY_VOLUME_CC)
    )
    ceil = max(EDIC_G4_THRESHOLD_GY, edic_std)
    return ed <= ceil + 1e-12, float(ed), float(ceil)


def repair_sub_ms_gap_rounding(
    d_arr: np.ndarray,
    t_arr: np.ndarray,
    dr_arr: np.ndarray,
    *,
    min_gap_h: float = 4.0,
    tol_h: float = 0.01,
) -> tuple[np.ndarray, int]:
    """Shift subsequent starts ONLY for sub-tol rounding dips in [min_gap_h - tol_h, min_gap_h)."""
    t_out = np.asarray(t_arr, dtype=np.float64).copy()
    d = np.asarray(d_arr, dtype=np.float64)
    dr = np.asarray(dr_arr, dtype=np.float64)
    n_fixed = 0
    if t_out.ndim == 2:
        for r in range(t_out.shape[0]):
            t_out[r], nf = repair_sub_ms_gap_rounding(
                d[r], t_out[r], dr[r], min_gap_h=min_gap_h, tol_h=tol_h
            )
            n_fixed += nf
        return t_out, n_fixed
    for i in range(1, t_out.size):
        prev_end = t_out[i - 1] + d[i - 1] / max(dr[i - 1], 1e-6)
        gap = t_out[i] - prev_end
        if (min_gap_h - tol_h) <= gap < min_gap_h:
            shift = (min_gap_h + 1e-4) - gap
            t_out[i:] += shift
            n_fixed += 1
    return t_out, n_fixed


def eval_l2_oars_vp(
    cohort: L2Cohort,
    vp_c: PairedVirtualCohort,
    d_gy: Tensor,
    t_h: Tensor,
    dr_h: Tensor,
    mask: Tensor,
    case_t: Tensor,
    dev: torch.device,
    *,
    apply_inner_re: bool,
) -> Tensor:
    """Evaluate [M, K_oars] NTCP on real Level 2 cohort DVHs using single-owner physics."""
    m_sz = d_gy.shape[0]
    d_tot = torch.sum(torch.where(mask, d_gy, torch.zeros_like(d_gy)), dim=1, keepdim=True)
    cols: list[Tensor] = []
    for sp in cohort.oar_specs:
        oid = sp.organ_id
        re_d = vp_c.inner_re[oid] if apply_inner_re else {}
        if sp.model_family == "LKB":
            rep = markov_lea_catcheside_cuda(d_gy, t_h, dr_h, sp.t_half_o_h, mask)
            td50: float | Tensor = float(sp.td50_gy or 1.0)
            if apply_inner_re and "td50_mult" in re_d:
                td50 = td50 * torch.tensor(re_d["td50_mult"], dtype=torch.float64, device=dev)
            nt, _, _ = eval_lkb_from_qeff_cuda(
                d_tot, rep.q_eff_total,
                cohort.s_bins[oid][case_t], cohort.v_bins[oid][case_t],
                td50, float(sp.m_val or 0.1), float(sp.n_val or 1.0), float(sp.rho_o_gy),
            )
            cols.append(nt.reshape(m_sz))
        elif oid == "swallowing_spcm_sgl":
            assert cohort.spcm_s is not None and cohort.spcm_v is not None
            assert cohort.sgl_s is not None and cohort.sgl_v is not None
            b0: float | Tensor = float(sp.logistic_intercept or -6.09) + (
                torch.tensor(re_d["intercept_shift"], dtype=torch.float64, device=dev)
                if apply_inner_re and "intercept_shift" in re_d
                else 0.0
            )
            cols.append(
                eval_christianen_logistic_cuda(
                    d_gy, cohort.spcm_s.expand(m_sz, -1), cohort.spcm_v.expand(m_sz, -1),
                    cohort.sgl_s.expand(m_sz, -1), cohort.sgl_v.expand(m_sz, -1), mask,
                    eqd2_mode=False, intercept=b0,
                    beta_spcm=float(sp.logistic_beta1 or 0.057),
                    beta_sgl=float(sp.logistic_beta2 or 0.037),
                ).reshape(m_sz)
            )
        else:
            b0_h: float | Tensor = float(sp.logistic_intercept or -3.13) + (
                torch.tensor(re_d["intercept_shift"], dtype=torch.float64, device=dev)
                if apply_inner_re and "intercept_shift" in re_d
                else 0.0
            )
            cols.append(
                eval_huang_logistic_cuda(
                    d_gy, cohort.s_bins[oid][case_t], cohort.v_bins[oid][case_t], mask,
                    con_chemo=1.0, intercept=b0_h,
                    beta_med=float(sp.logistic_beta1 or 0.0688),
                    beta_chemo=float(sp.logistic_beta2 or 1.50),
                ).reshape(m_sz)
            )
    return torch.stack(cols, dim=1)


def build_l2_virtual_cohort(
    cohort: L2Cohort, posterior_draws: np.ndarray, *, v_patients: int, seed: int
) -> PairedVirtualCohort:
    """Build PairedVirtualCohort resampling real patient anatomies & L2 stacked posterior."""
    rng = np.random.default_rng(seed)
    kin = sample_site_posterior_draws(
        cohort.site_id, posterior_draws, seed=seed + 3, n_draws=v_patients
    )
    case_idx = rng.integers(0, cohort.n_patients, size=v_patients, dtype=np.int64)
    st_idx = case_idx.copy() if cohort.config_id == "4_GBM" else np.zeros(v_patients, dtype=np.int64)  # noqa: E501
    strata_n = (
        np.array([int(np.sum(st_idx == s)) for s in range(cohort.n_patients)], dtype=np.int64)
        if cohort.config_id == "4_GBM"
        else np.array([v_patients], dtype=np.int64)
    )
    org_specs = [
        {
            "name": sp.organ_id, "organ_id": sp.organ_id, "model_family": sp.model_family,
            "tau": sp.tau, "td50_gy": sp.td50_gy, "m_val": sp.m_val,
            "n_val": sp.n_val, "rho_o_gy": sp.rho_o_gy,
        }
        for sp in cohort.oar_specs
    ]
    inner_re, _, _ = sample_inner_patient_susceptibility(
        v_patients, org_specs, rho_pat=0.25, sigma_pat=0.08, sigma_logit=0.40, rng=rng
    )
    z_tox = rng.standard_normal((v_patients, len(org_specs)))
    u_tox = correlated_copula_uniforms(z_tox, rho_event=0.25)
    return PairedVirtualCohort(
        config_id=cohort.config_id, site_id=cohort.site_id, v_patients=v_patients,
        strata_n=strata_n, stratum_idx=st_idx, case_idx=case_idx, kinetics=kin,
        organ_specs=org_specs, inner_re=inner_re, z_tox_indep=z_tox, u_tox=u_tox,
        obs_noise_v_log=stats.t.rvs(df=4.0, scale=0.12, size=(v_patients, 12), random_state=rng),
        obs_noise_h_logit=stats.t.rvs(df=4.0, scale=0.35, size=(v_patients, 12), random_state=rng),
        mask_v=rng.random((v_patients, 12)) >= 0.10, mask_h=rng.random((v_patients, 12)) >= 0.10,
    )


def select_posterior_lookahead_subset(
    w_pf: np.ndarray, m_pred: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-K weighted posterior particle approximation (NOT exact expectation; M-08)."""
    v, n_p = w_pf.shape
    k = max(1, min(int(m_pred), n_p))
    if k == n_p:
        idx = np.broadcast_to(np.arange(n_p, dtype=np.int64)[None, :], (v, n_p)).copy()
        w_sub = w_pf / np.maximum(np.sum(w_pf, axis=1, keepdims=True), 1e-300)
        return idx, w_sub
    idx = np.empty((v, k), dtype=np.int64)
    w_sub = np.empty((v, k), dtype=np.float64)
    strat = np.linspace(0, n_p - 1, k, dtype=np.int64)
    for vi in range(v):
        row = w_pf[vi]
        sel = strat if float(np.ptp(row)) <= 1e-15 else np.argpartition(row, -k)[-k:]
        idx[vi] = sel
        ws = row[sel]
        s = float(np.sum(ws))
        w_sub[vi] = ws / s if s > 1e-300 else (1.0 / k)
    return idx, w_sub


def predict_remaining_horizon_etcp(
    d_c: np.ndarray,
    t_c: np.ndarray,
    dr_c: np.ndarray,
    m_c: np.ndarray,
    eval_mask: np.ndarray,
    e_tcp_w: np.ndarray,
    pf_t: dict[str, Tensor],
    w_pf: np.ndarray,
    base_kin: SiteKineticsParams,
    dev: torch.device,
    *,
    m_pred: int = 64,
    chunk_evals: int = 262144,
) -> np.ndarray:
    """Top-K weighted particle look-ahead E[TCP] approximation per (vp, action); zero oracle."""
    v, n_act, n_fx = d_c.shape
    n_p = w_pf.shape[1]
    e_tcp = np.zeros((v, n_act), dtype=np.float64)
    e_tcp[:, -1] = e_tcp_w  # EARLY_STOP: no further fractions delivered

    run_mask = eval_mask.copy()
    run_mask[:, -1] = False
    va_pairs = np.argwhere(run_mask)
    if va_pairs.shape[0] == 0:
        return e_tcp

    sub_idx, w_sub = select_posterior_lookahead_subset(w_pf, m_pred=m_pred)
    k_pred = sub_idx.shape[1]
    d_flat = torch.tensor(d_c.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
    t_flat = torch.tensor(t_c.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
    dr_flat = torch.tensor(dr_c.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
    m_flat = torch.tensor(m_c.reshape(v * n_act, n_fx), dtype=torch.bool, device=dev)

    v_np = va_pairs[:, 0]
    a_np = va_pairs[:, 1]
    sched_np = np.repeat(v_np * n_act + a_np, k_pred)
    p_flat_np = (v_np[:, None] * n_p + sub_idx[v_np]).reshape(-1)
    sched_t = torch.tensor(sched_np, dtype=torch.long, device=dev)
    p_t = torch.tensor(p_flat_np, dtype=torch.long, device=dev)

    tcp_sub = torch.empty(int(sched_np.size), dtype=torch.float64, device=dev)
    for s0 in range(0, int(sched_np.size), chunk_evals):
        s1 = min(int(sched_np.size), s0 + chunk_evals)
        pb = p_t[s0:s1]
        kin_s: dict[str, Tensor] = {key: arr[pb] for key, arr in pf_t.items()}
        tcp_sub[s0:s1] = simulate_tumor_ode_lookahead_tcp_cuda(
            d_flat, t_flat, dr_flat, m_flat, sched_t[s0:s1], base_kin, kin_s, dt_sub=0.5
        )

    tcp_mat = tcp_sub.view(va_pairs.shape[0], k_pred).cpu().numpy()
    e_tcp[v_np, a_np] = np.sum(tcp_mat * w_sub[v_np], axis=1)
    return e_tcp


def summarize_l2_edic_outcomes(
    cohort: L2Cohort,
    vp: PairedVirtualCohort,
    d_deliv: np.ndarray,
    m_deliv: np.ndarray,
    d_std_tot: float,
    f_std: float,
) -> dict[str, float | None]:
    """Compute cohort-median EDIC and blood-pool summaries for std and delivered MPC arms."""
    res: dict[str, float | None] = {
        "edic_std_median_gy": None, "edic_mpc_median_gy": None,
        "pct_edic_std_gt_4gy": None, "pct_edic_mpc_gt_4gy": None,
        "d_blood_std_median_gy": None, "d_blood_mpc_median_gy": None,
    }
    if cohort.body_volume_cc is None or cohort.mbd_ratio is None:
        return res
    bvol = cohort.body_volume_cc.detach().cpu().numpy()
    mbd = cohort.mbd_ratio.detach().cpu().numpy()
    pi = vp.case_idx
    f_m = np.array([blood_fraction_factor(int(np.sum(m_deliv[i]))) for i in range(vp.v_patients)])
    d_m = np.sum(np.where(m_deliv, d_deliv, 0.0), axis=1)
    it_s = (mbd[pi] * d_std_tot) * bvol[pi] / JIN_BODY_VOLUME_CC
    it_m = (mbd[pi] * d_m) * bvol[pi] / JIN_BODY_VOLUME_CC
    if cohort.site_id == "NSCLC" and cohort.mld_ratio is not None and cohort.mhd_ratio is not None:
        mld = cohort.mld_ratio.detach().cpu().numpy()
        mhd = cohort.mhd_ratio.detach().cpu().numpy()
        es = 0.12 * mld[pi] * d_std_tot + 0.08 * mhd[pi] * d_std_tot + f_std * it_s
        em = 0.12 * mld[pi] * d_m + 0.08 * mhd[pi] * d_m + f_m * it_m
        res["edic_std_median_gy"] = float(np.median(es))
        res["edic_mpc_median_gy"] = float(np.median(em))
        res["pct_edic_std_gt_4gy"] = 100.0 * float(np.mean(es > 4.0))
        res["pct_edic_mpc_gt_4gy"] = 100.0 * float(np.mean(em > 4.0))
    else:
        res["d_blood_std_median_gy"] = float(np.median(f_std * it_s))
        res["d_blood_mpc_median_gy"] = float(np.median(f_m * it_m))
    return res


def compute_adverse_oar_susceptibility_stress_audit(
    vp: PairedVirtualCohort,
    sim: MpcSimulationResult,
    vp_no_safe_any: np.ndarray,
) -> dict[str, Any]:
    """Post-hoc stress audit on realized hidden OAR td50_mult (NEVER used by controller)."""
    td_cols = [
        np.asarray(d["td50_mult"], dtype=np.float64)
        for d in vp.inner_re.values() if "td50_mult" in d
    ]
    no_td = len(td_cols) == 0
    min_td = np.ones(vp.v_patients, dtype=np.float64) if no_td else np.min(np.stack(td_cols, axis=1), axis=1)  # noqa: E501
    tox_s = np.any(sim.tox_std, axis=1).astype(np.float64)
    tox_m = np.any(sim.tox_mpc, axis=1).astype(np.float64)
    dp = sim.p_plus_mpc - sim.p_plus_std

    def _stratum(q: float) -> dict[str, Any]:
        thr = float(np.quantile(min_td, q))
        m = min_td <= thr + 1e-15
        ps, pm = float(np.mean(tox_s[m])), float(np.mean(tox_m[m]))
        return {
            "n_vp": int(np.sum(m)), "min_td50_mult_threshold": round(thr, 6),
            "hat_p_comp_std": round(ps, 6), "hat_p_comp_mpc": round(pm, 6),
            "delta_p_comp": round(pm - ps, 6),
            "median_delta_p_plus": round(float(np.median(dp[m])), 6),
        }

    cleared = ~np.asarray(vp_no_safe_any, dtype=bool)
    comp_re_std = 1.0 - np.prod(1.0 - np.clip(sim.ntcp_std, 0.0, 1.0), axis=1)
    comp_re_mpc = 1.0 - np.prod(1.0 - np.clip(sim.ntcp_mpc, 0.0, 1.0), axis=1)
    ex_gt10 = comp_re_mpc > 0.10
    ex_d2 = (comp_re_mpc - comp_re_std) > 0.02
    ex_any = cleared & (ex_gt10 | ex_d2)
    return {
        "oar_guard_susceptibility_mode": "BLIND_NOMINAL_OAR_SUSCEPTIBILITY_WITH_CORRELATED_COPULA_GUARD",  # noqa: E501
        "uses_realized_td50_mult_posthoc_only": True,
        "has_lkb_td50_mult_organs": not no_td,
        "bottom_25pct_most_susceptible": _stratum(0.25),
        "bottom_10pct_most_susceptible": _stratum(0.10),
        "nominal_guard_accept_count": int(np.sum(cleared)),
        "nominal_guard_accept_re_exceed_count": int(np.sum(ex_any)),
        "nominal_guard_accept_re_exceed_rate": round(float(np.mean(ex_any)), 6),
        "realized_comp_ntcp_gt_10pct_given_cleared_rate": round(float(np.mean(cleared & ex_gt10)), 6),  # noqa: E501
        "realized_comp_ntcp_delta_gt_2pct_given_cleared_rate": round(float(np.mean(cleared & ex_d2)), 6),  # noqa: E501
        "realized_binary_tox_rate_given_cleared": round(float(np.mean(tox_m[cleared])), 6) if np.any(cleared) else None,  # noqa: E501
    }
