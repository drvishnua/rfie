"""Level 2 EDIC-enforced action selector, look-ahead audit & anatomy-clustered Holm."""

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
    """Select max E[P+] enforcing hard non-bypassable EDIC EARLY_STOP halt (C-01).

    Fallback hierarchy:
      1. Primary safe set: feas_act & sched_feas & ed_ok (EARLY_STOP gated by early_ok).
      2. Protective de-escalation: non-escalating actions satisfying sched_feas & ed_ok.
      3. Exhausted EDIC or schedule feasibility: ALWAYS halt (EARLY_STOP, n_act - 1).
         Never select a dose-adding action that violates ed_ok.
    """
    v, n_act = feas_act.shape
    stop_idx = n_act - 1
    non_esc_idxs = [
        i for i, (_, _, mult) in enumerate(ACTION_SPECS) if i != stop_idx and mult <= 1.0 + 1e-9
    ]
    best_a = np.zeros(v, dtype=np.int64)
    fb_used = np.zeros(v, dtype=bool)
    tel: dict[str, int] = {
        "no_safe_action_count": 0, "residual_guard_breach_count": 0,
        "edic_residual_breach_count": 0, "edic_no_safe_halt_count": 0,
        "no_sched_feas_halt_count": 0, "no_safe_non_worsening_deesc_count": 0,
        "n_all_fail_oar_cap": 0, "n_all_fail_comp_guard": 0,
        "n_all_fail_sched_feas": 0, "n_all_fail_edic_guard": 0,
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

        cand_ne = [i for i in non_esc_idxs if bool(sched_feas[vi, i]) and bool(ed_ok[vi, i])]
        if not cand_ne:
            # Tier 2: NEVER deliver a dose-adding action that violates ed_ok -> ALWAYS EARLY_STOP.
            best_a[vi] = stop_idx
            has_sched_ne = any(bool(sched_feas[vi, i]) for i in non_esc_idxs)
            if has_sched_ne:
                tel["edic_no_safe_halt_count"] += 1
            else:
                tel["no_sched_feas_halt_count"] += 1
            if not bool(ed_ok[vi, stop_idx]):
                tel["edic_residual_breach_count"] += 1
                tel["residual_guard_breach_count"] += 1
            continue

        best_ne = min(
            cand_ne,
            key=lambda i: (round(float(p_comp_pred[vi, i]), 9), float(ACTION_SPECS[i][2])),
        )
        best_a[vi] = int(best_ne)
        oar_pass = bool(oar_ok[vi, best_ne])
        comp_pass = float(p_comp_pred[vi, best_ne]) <= float(comp_std_guard[vi]) + 1e-9
        if comp_pass and oar_pass:
            tel["no_safe_non_worsening_deesc_count"] += 1
        else:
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
    eval_mask: np.ndarray | None = None,
    m_pred: int = 64,
) -> dict[str, float]:
    """Compare top-K vs full-particle look-ahead E[TCP], action agreement & regret (M-08)."""
    v_n, n_act, _ = d_c.shape
    em = np.ones((v_n, n_act), dtype=bool) if eval_mask is None else np.asarray(eval_mask, bool)
    e_top = predict_remaining_horizon_etcp(
        d_c, t_c, dr_c, m_c, em, e_tcp_w, pf_t, w_pf, base_kin, dev, m_pred=m_pred
    )
    e_all = predict_remaining_horizon_etcp(
        d_c, t_c, dr_c, m_c, em, e_tcp_w, pf_t, w_pf, base_kin, dev, m_pred=int(w_pf.shape[1])
    )
    errs: list[float] = []
    agrees: list[float] = []
    regrets: list[float] = []
    for vi in range(v_n):
        active = em[vi]
        if not np.any(active):
            continue
        non_stop = active.copy()
        non_stop[-1] = False
        if np.any(non_stop):
            errs.extend(np.abs(e_top[vi, non_stop] - e_all[vi, non_stop]).tolist())
        b_top = int(np.argmax(np.where(active, e_top[vi], -1e9)))
        b_all = int(np.argmax(np.where(active, e_all[vi], -1e9)))
        agrees.append(1.0 if b_top == b_all else 0.0)
        regrets.append(max(0.0, float(e_all[vi, b_all] - e_all[vi, b_top])))
    ess = float(np.mean(1.0 / np.maximum(np.sum(w_pf ** 2, axis=1), 1e-300)))
    return {
        "m_pred": float(min(m_pred, w_pf.shape[1])),
        "n_particles_full": float(w_pf.shape[1]),
        "n_decisions_audited": float(len(agrees)),
        "mean_ess": round(ess, 2),
        "max_abs_err": round(float(max(errs, default=0.0)), 6),
        "mean_abs_err": round(float(np.mean(errs) if errs else 0.0), 6),
        "action_agreement_rate": round(float(np.mean(agrees) if agrees else 1.0), 6),
        "mean_chosen_etcp_regret": round(float(np.mean(regrets) if regrets else 0.0), 6),
        "max_chosen_etcp_regret": round(float(max(regrets, default=0.0)), 6),
    }


def merge_lookahead_audits(audits: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate per-week multi-decision look-ahead truncation audits into one summary."""
    if not audits:
        return {}
    ws = np.array([max(a.get("n_decisions_audited", 0.0), 0.0) for a in audits], dtype=np.float64)
    tot = float(np.sum(ws))
    if tot <= 0.0:
        return audits[0]
    w_norm = ws / tot
    return {
        "m_pred": float(audits[0]["m_pred"]),
        "n_particles_full": float(audits[0]["n_particles_full"]),
        "n_decisions_audited": tot,
        "mean_ess": round(float(np.sum(w_norm * [a["mean_ess"] for a in audits])), 2),
        "max_abs_err": round(float(max(a["max_abs_err"] for a in audits)), 6),
        "mean_abs_err": round(float(np.sum(w_norm * [a["mean_abs_err"] for a in audits])), 6),
        "action_agreement_rate": round(
            float(np.sum(w_norm * [a["action_agreement_rate"] for a in audits])), 6
        ),
        "mean_chosen_etcp_regret": round(
            float(np.sum(w_norm * [a["mean_chosen_etcp_regret"] for a in audits])), 6
        ),
        "max_chosen_etcp_regret": round(float(max(a["max_chosen_etcp_regret"] for a in audits)), 6),
    }


def _safe_wilcoxon(diffs: np.ndarray, *, alternative: str = "two-sided") -> tuple[float, str]:
    """Paired Wilcoxon with explicit EXACT vs TIE_CORRECTED_ASYMPTOTIC_NORMAL branch tag."""
    nz = diffs[np.abs(diffs) > 1e-15]
    if nz.size == 0:
        return 1.0, "EXACT_ALL_ZERO"
    has_ties = np.unique(np.abs(nz)).size < nz.size
    if nz.size <= 25 and not has_ties:
        res = stats.wilcoxon(nz, alternative=alternative, method="exact")
        return float(res.pvalue), "EXACT"
    res = stats.wilcoxon(nz, alternative=alternative, method="approx", correction=True)
    return float(res.pvalue), "TIE_CORRECTED_ASYMPTOTIC_NORMAL"


def compute_anatomy_clustered_inference(
    case_idx: np.ndarray,
    p_plus_std: np.ndarray,
    p_plus_mpc: np.ndarray,
    tox_comp_std: np.ndarray,
    tox_comp_mpc: np.ndarray,
    *,
    serial_mpc_by_organ: dict[str, np.ndarray] | None = None,
    edic_std: np.ndarray | None = None,
    edic_mpc: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Case-level paired Wilcoxon, one-sided safety/efficacy IUT & cluster-bootstrap 95% CIs."""
    u_cases = np.unique(case_idx)
    n_c = int(u_cases.size)
    dp_c = np.empty(n_c, dtype=np.float64)
    dc_c = np.empty(n_c, dtype=np.float64)
    pc_m = np.empty(n_c, dtype=np.float64)
    de_c = np.empty(n_c, dtype=np.float64) if (edic_std is not None and edic_mpc is not None) else None  # noqa: E501
    for i, cid in enumerate(u_cases):
        m = case_idx == cid
        dp_c[i] = float(np.mean(p_plus_mpc[m] - p_plus_std[m]))
        pc_m[i] = float(np.mean(tox_comp_mpc[m].astype(float)))
        dc_c[i] = pc_m[i] - float(np.mean(tox_comp_std[m].astype(float)))
        if de_c is not None and edic_std is not None and edic_mpc is not None:
            de_c[i] = 100.0 * float(np.mean((edic_mpc[m] > 4.0).astype(float) - (edic_std[m] > 4.0).astype(float)))  # noqa: E501

    p_dp, br_dp = _safe_wilcoxon(dp_c, alternative="two-sided")
    p_dc, br_dc = _safe_wilcoxon(dc_c, alternative="two-sided")
    p_ni, br_ni = _safe_wilcoxon(dc_c - 0.02, alternative="less")
    p_abs, br_abs = _safe_wilcoxon(pc_m - 0.10, alternative="less")
    p_eff_1s, br_eff_1s = _safe_wilcoxon(dp_c, alternative="greater")

    serial_veto = False
    serial_rates: dict[str, float] = {}
    if serial_mpc_by_organ:
        for oid, arr in serial_mpc_by_organ.items():
            r_mean = float(np.mean(arr.astype(float)))
            serial_rates[oid] = round(r_mean, 6)
            if r_mean > 0.005:
                serial_veto = True
    mean_comp_mpc = float(np.mean(pc_m))
    safety_veto = bool((mean_comp_mpc > 0.10) or serial_veto)
    testable = n_c >= 10
    p_saf_iut = max(p_ni, p_abs)

    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, n_c, size=(n_boot, n_c))
    b_dc = np.mean(dc_c[idx_b], axis=1)
    b_dp_med = np.median(dp_c[idx_b], axis=1)
    b_dp_mean = np.mean(dp_c[idx_b], axis=1)

    out: dict[str, Any] = {
        "n_unique_anatomies": n_c, "n_bootstrap": n_boot,
        "anatomy_cluster_testable": testable,
        "mean_delta_comp": round(float(np.mean(dc_c)), 6),
        "mean_p_comp_mpc_anatomy": round(mean_comp_mpc, 6),
        "delta_comp_ci95": [round(float(np.quantile(b_dc, 0.025)), 6), round(float(np.quantile(b_dc, 0.975)), 6)],  # noqa: E501
        "delta_comp_wilcoxon_p": p_dc, "delta_comp_wilcoxon_branch": br_dc,
        "p_ni_anatomy": p_ni, "p_ni_anatomy_branch": br_ni,
        "p_abs_anatomy": p_abs, "p_abs_anatomy_branch": br_abs,
        "p_safety_iut_anatomy": p_saf_iut,
        "safety_veto_anatomy": safety_veto,
        "serial_mpc_mean_by_organ": serial_rates,
        "median_delta_p_plus": round(float(np.median(dp_c)), 6),
        "median_delta_p_plus_ci95": [round(float(np.quantile(b_dp_med, 0.025)), 6), round(float(np.quantile(b_dp_med, 0.975)), 6)],  # noqa: E501
        "mean_delta_p_plus": round(float(np.mean(dp_c)), 6),
        "mean_delta_p_plus_ci95": [round(float(np.quantile(b_dp_mean, 0.025)), 6), round(float(np.quantile(b_dp_mean, 0.975)), 6)],  # noqa: E501
        "delta_p_plus_wilcoxon_p": p_dp, "delta_p_plus_wilcoxon_branch": br_dp,
        "p_efficacy_onesided_anatomy": p_eff_1s,
        "p_efficacy_onesided_anatomy_branch": br_eff_1s,
        "positive_median_delta_p_plus": bool(float(np.median(dp_c)) > 0.0),
    }
    if not testable:
        out["untestable_reason"] = (
            f"N_unique={n_c} synthetic archetypes precludes non-parametric testing at alpha=0.025"
        )
    if de_c is not None:
        b_de = np.mean(de_c[idx_b], axis=1)
        out["mean_delta_pct_edic_gt_4gy"] = round(float(np.mean(de_c)), 4)
        out["delta_pct_edic_gt_4gy_ci95"] = [round(float(np.quantile(b_de, 0.025)), 4), round(float(np.quantile(b_de, 0.975)), 4)]  # noqa: E501
    return out


def _holm_stepdown(p_map: dict[str, float], alpha: float) -> tuple[dict[str, bool], dict[str, float]]:  # noqa: E501
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(ordered)
    confirmed: dict[str, bool] = {}
    adj: dict[str, float] = {}
    running_max = 0.0
    stopped = False
    for rank, (site, pval) in enumerate(ordered):
        ap = min(1.0, max(running_max, pval * (m - rank)))
        running_max = ap
        adj[site] = float(ap)
        if not stopped and pval <= alpha / (m - rank):
            confirmed[site] = True
        else:
            stopped = True
            confirmed[site] = False
    return confirmed, adj


def apply_anatomy_clustered_holm(
    sites_out: dict[str, dict[str, Any]],
    primary_sites: list[str],
    *,
    alpha_safety: float = 0.025,
    alpha_efficacy: float = 0.05,
) -> dict[str, Any]:
    """Holm-Bonferroni strictly on unique-anatomy p-values (M-04)."""
    p_saf = {
        s: 1.0 if bool(sites_out[s]["anatomy_clustered_inference"]["safety_veto_anatomy"])
        else float(sites_out[s]["anatomy_clustered_inference"]["p_safety_iut_anatomy"])
        for s in primary_sites
    }
    p_eff = {
        s: 1.0 if not bool(sites_out[s]["anatomy_clustered_inference"]["positive_median_delta_p_plus"])  # noqa: E501
        else float(sites_out[s]["anatomy_clustered_inference"]["p_efficacy_onesided_anatomy"])
        for s in primary_sites
    }
    saf_conf, saf_adj = _holm_stepdown(p_saf, alpha_safety)
    eff_conf, eff_adj = _holm_stepdown(p_eff, alpha_efficacy)
    return {
        "estimand_scope": "UNIQUE_ANATOMY_CLUSTERED_PRIMARY_INFERENCE",
        "primary_sites": list(primary_sites),
        "alpha_safety": alpha_safety, "alpha_efficacy": alpha_efficacy,
        "safety_raw_p_by_site": p_saf, "safety_holm_adj_p_by_site": saf_adj,
        "safety_confirmed_by_site": saf_conf,
        "all_primary_safety_confirmed": all(saf_conf.values()),
        "efficacy_raw_p_by_site": p_eff, "efficacy_holm_adj_p_by_site": eff_adj,
        "efficacy_confirmed_by_site": eff_conf,
        "all_primary_efficacy_confirmed": all(eff_conf.values()),
    }
