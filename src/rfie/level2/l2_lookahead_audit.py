"""Stratified multi-chunk, multi-anatomy, multi-week look-ahead truncation audit (M-08)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from rfie.level2.l2_mpc_helpers import predict_remaining_horizon_etcp
from rfie.physics.tumor_ode_cuda import SiteKineticsParams

REGRET_THRESHOLD_MEAN: float = 0.005
REGRET_THRESHOLD_MAX: float = 0.025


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
    anatomy_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare top-K vs full-particle look-ahead E[TCP], agreement & regret (M-08)."""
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
    used_anat: set[int] = set()
    for vi in range(v_n):
        active = em[vi]
        if int(np.sum(active)) < 2:
            continue
        non_stop = active.copy()
        non_stop[-1] = False
        if np.any(non_stop):
            errs.extend(np.abs(e_top[vi, non_stop] - e_all[vi, non_stop]).tolist())
        b_top = int(np.argmax(np.where(active, e_top[vi], -1e9)))
        b_all = int(np.argmax(np.where(active, e_all[vi], -1e9)))
        agrees.append(1.0 if b_top == b_all else 0.0)
        regrets.append(max(0.0, float(e_all[vi, b_all] - e_all[vi, b_top])))
        if anatomy_ids is not None:
            used_anat.add(int(anatomy_ids[vi]))

    ess = float(np.mean(1.0 / np.maximum(np.sum(w_pf ** 2, axis=1), 1e-300)))
    n_aud = len(agrees)
    if n_aud == 0:
        return {
            "status": "NOT_EVALUATED_NO_MULTI_ACTION_FEASIBLE_SET",
            "m_pred": float(min(m_pred, w_pf.shape[1])),
            "n_particles_full": float(w_pf.shape[1]),
            "n_decisions_audited": 0.0,
            "n_unique_anatomies_covered": 0,
            "mean_ess": round(ess, 2),
            "max_abs_err": None, "mean_abs_err": None,
            "action_agreement_rate": None,
            "mean_chosen_etcp_regret": None, "max_chosen_etcp_regret": None,
            "regret_threshold_mean": REGRET_THRESHOLD_MEAN,
            "regret_threshold_max": REGRET_THRESHOLD_MAX,
            "regret_gate_passed": None,
        }
    mr = float(np.mean(regrets))
    xr = float(max(regrets))
    return {
        "status": "EVALUATED",
        "m_pred": float(min(m_pred, w_pf.shape[1])),
        "n_particles_full": float(w_pf.shape[1]),
        "n_decisions_audited": float(n_aud),
        "n_unique_anatomies_covered": len(used_anat),
        "mean_ess": round(ess, 2),
        "max_abs_err": round(float(max(errs, default=0.0)), 6),
        "mean_abs_err": round(float(np.mean(errs) if errs else 0.0), 6),
        "action_agreement_rate": round(float(np.mean(agrees)), 6),
        "mean_chosen_etcp_regret": round(mr, 6),
        "max_chosen_etcp_regret": round(xr, 6),
        "regret_threshold_mean": REGRET_THRESHOLD_MEAN,
        "regret_threshold_max": REGRET_THRESHOLD_MAX,
        "regret_gate_passed": bool(mr <= REGRET_THRESHOLD_MEAN and xr <= REGRET_THRESHOLD_MAX),
    }


def merge_lookahead_audits(
    audits: list[dict[str, Any]], *, unique_anatomies_total: int | None = None
) -> dict[str, Any]:
    """Aggregate stratified multi-chunk, multi-week look-ahead audits cleanly (M-08)."""
    if not audits:
        return {
            "status": "NOT_EVALUATED_NO_MULTI_ACTION_FEASIBLE_SET",
            "n_decisions_audited": 0.0, "action_agreement_rate": None,
            "mean_chosen_etcp_regret": None, "max_chosen_etcp_regret": None,
            "regret_threshold_mean": REGRET_THRESHOLD_MEAN,
            "regret_threshold_max": REGRET_THRESHOLD_MAX,
            "regret_gate_passed": None,
        }
    evald = [a for a in audits if a.get("status") == "EVALUATED" and a.get("n_decisions_audited", 0) > 0]  # noqa: E501
    if not evald:
        a0 = dict(audits[0])
        a0.update({
            "status": "NOT_EVALUATED_NO_MULTI_ACTION_FEASIBLE_SET",
            "n_decisions_audited": 0.0, "action_agreement_rate": None,
            "mean_chosen_etcp_regret": None, "max_chosen_etcp_regret": None,
            "regret_threshold_mean": REGRET_THRESHOLD_MEAN,
            "regret_threshold_max": REGRET_THRESHOLD_MAX,
            "regret_gate_passed": None,
        })
        return a0
    ws = np.array([float(a["n_decisions_audited"]) for a in evald], dtype=np.float64)
    tot = float(np.sum(ws))
    wn = ws / tot
    mr = float(np.sum(wn * [float(a["mean_chosen_etcp_regret"]) for a in evald]))
    xr = float(max(float(a["max_chosen_etcp_regret"]) for a in evald))
    out: dict[str, Any] = {
        "status": "EVALUATED",
        "m_pred": float(evald[0]["m_pred"]),
        "n_particles_full": float(evald[0]["n_particles_full"]),
        "n_decisions_audited": tot,
        "n_chunks_audited": len(evald),
        "mean_ess": round(float(np.sum(wn * [float(a["mean_ess"]) for a in evald])), 2),
        "max_abs_err": round(float(max(float(a["max_abs_err"]) for a in evald)), 6),
        "mean_abs_err": round(float(np.sum(wn * [float(a["mean_abs_err"]) for a in evald])), 6),
        "action_agreement_rate": round(
            float(np.sum(wn * [float(a["action_agreement_rate"]) for a in evald])), 6
        ),
        "mean_chosen_etcp_regret": round(mr, 6),
        "max_chosen_etcp_regret": round(xr, 6),
        "regret_threshold_mean": REGRET_THRESHOLD_MEAN,
        "regret_threshold_max": REGRET_THRESHOLD_MAX,
        "regret_gate_passed": bool(mr <= REGRET_THRESHOLD_MEAN and xr <= REGRET_THRESHOLD_MAX),
    }
    if unique_anatomies_total is not None:
        out["n_unique_anatomies_covered"] = int(unique_anatomies_total)
    return out


def select_stratified_audit_indices(
    feas_np: np.ndarray,
    case_idx: np.ndarray,
    budget: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select multi-action feasible VPs covering distinct unique anatomies first (M-08)."""
    elig = np.flatnonzero(np.sum(feas_np, axis=1) >= 2)
    if elig.size == 0 or budget <= 0:
        return np.zeros(0, dtype=np.int64)
    rng.shuffle(elig)
    first_pass: list[int] = []
    rest: list[int] = []
    seen_c: set[int] = set()
    for vi in elig.tolist():
        c = int(case_idx[vi])
        if c not in seen_c:
            seen_c.add(c)
            first_pass.append(vi)
        else:
            rest.append(vi)
    chosen = (first_pass + rest)[:budget]
    return np.asarray(sorted(chosen), dtype=np.int64)
