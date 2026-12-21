"""Level 2 EDIC-enforced action selector, look-ahead truncation audit & anatomy stats."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from rfie.level2.l2_mpc_helpers import predict_remaining_horizon_etcp
from rfie.physics.tumor_ode_cuda import SiteKineticsParams
from rfie.simulation.mpc_temporal_actions import ACTION_SPECS


def select_safe_action_l2_with_edic(
    feas_act: np.ndarray,
    e_tcp: np.ndarray,
    p_comp_pred: np.ndarray,
    comp_std_guard: np.ndarray,
    early_ok: np.ndarray,
    *,
    sched_feas: np.ndarray,
    ed_ok: np.ndarray,
    oar_ok: np.ndarray,
    comp_ok: np.ndarray,
    telemetry_out: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select max E[P+] respecting OAR, comp, sched_feas AND ed_ok on every fallback (C-01).

    If no action satisfies both sched_feas and ed_ok:
      - Selects EARLY_STOP if early_ok and ed_ok[stop_idx] and sched_feas[stop_idx]
      - Otherwise logs explicit NO_EDIC_SAFE_ACTION emergency fallback and increments
        edic_residual_breach_count + residual_guard_breach_count.
    """
    v, n_act = feas_act.shape
    stop_idx = n_act - 1
    non_esc_idxs = [
        i for i, (_, _, mult) in enumerate(ACTION_SPECS) if i != stop_idx and mult <= 1.0 + 1e-9
    ]
    best_a = np.zeros(v, dtype=np.int64)
    fb_used = np.zeros(v, dtype=bool)
    tel: dict[str, int] = {
        "no_safe_action_count": 0,
        "residual_guard_breach_count": 0,
        "edic_residual_breach_count": 0,
        "edic_no_safe_halt_count": 0,
        "no_sched_feas_halt_count": 0,
        "no_safe_non_worsening_deesc_count": 0,
        "n_all_fail_oar_cap": 0,
        "n_all_fail_comp_guard": 0,
        "n_all_fail_sched_feas": 0,
        "n_all_fail_edic_guard": 0,
    }
    for vi in range(v):
        f_row = feas_act[vi] & sched_feas[vi] & ed_ok[vi]
        if not early_ok[vi]:
            f_row[stop_idx] = False
        if np.any(f_row):
            sc = np.where(f_row, e_tcp[vi] * (1.0 - p_comp_pred[vi]), -1.0)
            best_a[vi] = int(np.argmax(sc))
            continue

        fb_used[vi] = True
        tel["no_safe_action_count"] += 1
        if not np.any(oar_ok[vi]):
            tel["n_all_fail_oar_cap"] += 1
        if not np.any(comp_ok[vi]):
            tel["n_all_fail_comp_guard"] += 1
        if not np.any(sched_feas[vi]):
            tel["n_all_fail_sched_feas"] += 1
        if not np.any(ed_ok[vi]):
            tel["n_all_fail_edic_guard"] += 1

        # Intersect ALL fallback candidates with BOTH sched_feas AND ed_ok!
        cand_ne = [i for i in non_esc_idxs if bool(sched_feas[vi, i]) and bool(ed_ok[vi, i])]
        if not cand_ne:
            # Explicit halt if EARLY_STOP satisfies sched_feas AND ed_ok.
            if bool(early_ok[vi]) and bool(sched_feas[vi, stop_idx]) and bool(ed_ok[vi, stop_idx]):
                best_a[vi] = stop_idx
                tel["edic_no_safe_halt_count"] += 1
                continue
            # If sched_feas passed for some non-escalating actions but ALL failed ed_ok,
            # perform explicit NO_EDIC_SAFE_ACTION fallback and ALWAYS log EDIC breach.
            cand_sched_only = [i for i in non_esc_idxs if bool(sched_feas[vi, i])]
            if not cand_sched_only:
                best_a[vi] = stop_idx
                tel["no_sched_feas_halt_count"] += 1
                if not bool(ed_ok[vi, stop_idx]):
                    tel["edic_residual_breach_count"] += 1
                    tel["residual_guard_breach_count"] += 1
                continue
            best_ne = min(
                cand_sched_only,
                key=lambda i: (round(float(p_comp_pred[vi, i]), 9), float(ACTION_SPECS[i][2])),
            )
            best_a[vi] = int(best_ne)
            tel["edic_no_safe_halt_count"] += 1
            tel["edic_residual_breach_count"] += 1
            tel["residual_guard_breach_count"] += 1
            continue

        best_ne = min(
            cand_ne,
            key=lambda i: (round(float(p_comp_pred[vi, i]), 9), float(ACTION_SPECS[i][2])),
        )
        best_a[vi] = int(best_ne)
        ed_pass = bool(ed_ok[vi, best_ne])
        oar_pass = bool(oar_ok[vi, best_ne])
        comp_pass = float(p_comp_pred[vi, best_ne]) <= float(comp_std_guard[vi]) + 1e-9
        if comp_pass and oar_pass and ed_pass:
            tel["no_safe_non_worsening_deesc_count"] += 1
        else:
            if not ed_pass:
                tel["edic_residual_breach_count"] += 1
            tel["residual_guard_breach_count"] += 1

    if telemetry_out is not None:
        for k, val in tel.items():
            telemetry_out[k] = telemetry_out.get(k, 0) + val
    return best_a, fb_used


def audit_top_k_lookahead_truncation(
    d_c: np.ndarray,
    t_c: np.ndarray,
    dr_c: np.ndarray,
    m_c: np.ndarray,
    e_tcp_w: np.ndarray,
    pf_t: dict[str, Tensor],
    w_pf: np.ndarray,
    base_kin: SiteKineticsParams,
    dev: torch.device,
    *,
    m_pred: int = 64,
) -> dict[str, float]:
    """Compare top-K weighted particle look-ahead vs full all-particle expectation (M-08)."""
    v_n, n_act, _ = d_c.shape
    eval_m = np.ones((v_n, n_act), dtype=bool)
    e_top = predict_remaining_horizon_etcp(
        d_c, t_c, dr_c, m_c, eval_m, e_tcp_w, pf_t, w_pf, base_kin, dev, m_pred=m_pred
    )
    e_all = predict_remaining_horizon_etcp(
        d_c, t_c, dr_c, m_c, eval_m, e_tcp_w, pf_t, w_pf, base_kin, dev, m_pred=int(w_pf.shape[1])
    )
    diff = np.abs(e_top[:, :-1] - e_all[:, :-1])
    ess = float(np.mean(1.0 / np.maximum(np.sum(w_pf ** 2, axis=1), 1e-300)))
    return {
        "m_pred": float(min(m_pred, w_pf.shape[1])),
        "n_particles_full": float(w_pf.shape[1]),
        "mean_ess": round(ess, 2),
        "max_abs_err": round(float(np.max(diff)), 6),
        "mean_abs_err": round(float(np.mean(diff)), 6),
    }


def _safe_wilcoxon(diffs: np.ndarray) -> tuple[float, str]:
    """Two-sided paired Wilcoxon with explicit EXACT vs TIE_CORRECTED_ASYMPTOTIC_NORMAL tag."""
    nz = diffs[np.abs(diffs) > 1e-15]
    if nz.size == 0:
        return 1.0, "EXACT_ALL_ZERO"
    has_ties = np.unique(np.abs(nz)).size < nz.size
    if nz.size <= 25 and not has_ties:
        res = stats.wilcoxon(nz, alternative="two-sided", method="exact")
        return float(res.pvalue), "EXACT"
    res = stats.wilcoxon(nz, alternative="two-sided", method="approx", correction=True)
    return float(res.pvalue), "TIE_CORRECTED_ASYMPTOTIC_NORMAL"


def compute_anatomy_clustered_inference(
    case_idx: np.ndarray,
    p_plus_std: np.ndarray,
    p_plus_mpc: np.ndarray,
    tox_comp_std: np.ndarray,
    tox_comp_mpc: np.ndarray,
    *,
    edic_std: np.ndarray | None = None,
    edic_mpc: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Case-level paired Wilcoxon & cluster bootstrap 95% CIs over unique real CT anatomies."""
    u_cases = np.unique(case_idx)
    n_c = int(u_cases.size)
    dp_c = np.empty(n_c, dtype=np.float64)
    dc_c = np.empty(n_c, dtype=np.float64)
    de_c = np.empty(n_c, dtype=np.float64) if (edic_std is not None and edic_mpc is not None) else None  # noqa: E501
    for i, cid in enumerate(u_cases):
        m = case_idx == cid
        dp_c[i] = float(np.mean(p_plus_mpc[m] - p_plus_std[m]))
        dc_c[i] = float(np.mean(tox_comp_mpc[m].astype(float) - tox_comp_std[m].astype(float)))
        if de_c is not None and edic_std is not None and edic_mpc is not None:
            de_c[i] = 100.0 * float(np.mean((edic_mpc[m] > 4.0).astype(float) - (edic_std[m] > 4.0).astype(float)))  # noqa: E501

    p_dp, br_dp = _safe_wilcoxon(dp_c)
    p_dc, br_dc = _safe_wilcoxon(dc_c)
    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, n_c, size=(n_boot, n_c))
    b_dc = np.mean(dc_c[idx_b], axis=1)
    b_dp_med = np.median(dp_c[idx_b], axis=1)
    b_dp_mean = np.mean(dp_c[idx_b], axis=1)

    out: dict[str, Any] = {
        "n_unique_anatomies": n_c,
        "n_bootstrap": n_boot,
        "mean_delta_comp": round(float(np.mean(dc_c)), 6),
        "delta_comp_ci95": [round(float(np.quantile(b_dc, 0.025)), 6), round(float(np.quantile(b_dc, 0.975)), 6)],  # noqa: E501
        "delta_comp_wilcoxon_p": p_dc,
        "delta_comp_wilcoxon_branch": br_dc,
        "median_delta_p_plus": round(float(np.median(dp_c)), 6),
        "median_delta_p_plus_ci95": [round(float(np.quantile(b_dp_med, 0.025)), 6), round(float(np.quantile(b_dp_med, 0.975)), 6)],  # noqa: E501
        "mean_delta_p_plus": round(float(np.mean(dp_c)), 6),
        "mean_delta_p_plus_ci95": [round(float(np.quantile(b_dp_mean, 0.025)), 6), round(float(np.quantile(b_dp_mean, 0.975)), 6)],  # noqa: E501
        "delta_p_plus_wilcoxon_p": p_dp,
        "delta_p_plus_wilcoxon_branch": br_dp,
    }
    if de_c is not None:
        b_de = np.mean(de_c[idx_b], axis=1)
        out["mean_delta_pct_edic_gt_4gy"] = round(float(np.mean(de_c)), 4)
        out["delta_pct_edic_gt_4gy_ci95"] = [round(float(np.quantile(b_de, 0.025)), 4), round(float(np.quantile(b_de, 0.975)), 4)]  # noqa: E501
    return out
