"""Joint temporal + dose remaining-horizon action space & hard safety fallback (SCI-04/05)."""

from __future__ import annotations

import numpy as np

ACTION_SPECS: tuple[tuple[str, str, float], ...] = (
    ("STD_0.80", "STANDARD_CADENCE", 0.80),
    ("STD_0.90", "STANDARD_CADENCE", 0.90),
    ("STD_1.00", "STANDARD_CADENCE", 1.00),
    ("STD_1.10", "STANDARD_CADENCE", 1.10),
    ("ACCEL_0.90", "ACCELERATED_COMPRESSED", 0.90),
    ("ACCEL_1.00", "ACCELERATED_COMPRESSED", 1.00),
    ("ACCEL_1.10", "ACCELERATED_COMPRESSED", 1.10),
    ("BREAK_0.85", "EXTENDED_REPAIR_BREAK", 0.85),
    ("BREAK_1.00", "EXTENDED_REPAIR_BREAK", 1.00),
    ("BREAK_1.10", "EXTENDED_REPAIR_BREAK", 1.10),
    ("HYPO_FEWER_FX", "HYPOFRACT_FEWER_FX", 1.20),
    ("EARLY_STOP", "EARLY_STOP", 0.0),
)
MAX_OTT_H: float = 56.0 * 24.0
BASE_MIN_GAP_H: float = 4.0
MIN_GAP_H: float = 6.0


def is_temporal_schedule_feasible(
    d_row: np.ndarray,
    t_row: np.ndarray,
    dr_row: np.ndarray,
    m_row: np.ndarray,
    *,
    min_gap_h: float = BASE_MIN_GAP_H,
    max_ott_days: float = 56.0,
    max_dose_gy: float = 8.0,
    action_name: str | None = None,
) -> bool:
    """Verify active slots satisfy dose bounds, gap bounds (>=4h base, >=6h ACCEL), OTT <= 56d."""
    req_gap_h = max(min_gap_h, MIN_GAP_H) if (action_name and action_name.startswith("ACCEL_")) else min_gap_h  # noqa: E501
    act = np.flatnonzero(m_row)
    if act.size == 0:
        return True
    da, ta, dra = d_row[act], t_row[act], dr_row[act]
    if float(np.min(da)) < 0.50 - 1e-9 or float(np.max(da)) > max_dose_gy + 1e-9:
        return False
    taus = da / np.maximum(dra, 1e-6)
    if act.size > 1:
        gaps = ta[1:] - (ta[:-1] + taus[:-1])
        if float(np.min(gaps)) < req_gap_h - 1e-9:
            return False
    ott_h = float(ta[-1] + taus[-1] - ta[0])
    return ott_h <= max_ott_days * 24.0 + 1e-9


def _reconstruct_times_from_gaps(
    t_prev_end: float,
    d_rem: np.ndarray,
    dr_rem: np.ndarray,
    gaps_rem: np.ndarray,
    min_gap_h: float = BASE_MIN_GAP_H,
) -> tuple[np.ndarray, int]:
    """Recompute start times from t_prev_end, dropping tail slots if OTT > 56d."""
    k_rem = int(d_rem.shape[0])
    if k_rem == 0:
        return np.empty(0, dtype=np.float64), 0
    taus = d_rem / np.maximum(dr_rem, 1e-6)
    gaps = np.maximum(gaps_rem, min_gap_h)
    keep_n = k_rem
    while keep_n > 0 and (t_prev_end + float(np.sum(taus[:keep_n])) + keep_n * min_gap_h) > MAX_OTT_H - 1e-6:  # noqa: E501
        keep_n -= 1
    if keep_n == 0:
        return np.empty(0, dtype=np.float64), 0
    taus, gaps = taus[:keep_n], gaps[:keep_n]
    avail_gap = max(0.0, MAX_OTT_H - t_prev_end - float(np.sum(taus)) - 1e-6)
    min_req = min_gap_h * keep_n
    if float(np.sum(gaps)) > avail_gap:
        if avail_gap <= min_req:
            gaps = np.full(keep_n, min_gap_h, dtype=np.float64)
        else:
            scale = (avail_gap - min_req) / max(float(np.sum(gaps)) - min_req, 1e-12)
            gaps = min_gap_h + (gaps - min_gap_h) * scale
    t_out = np.empty(keep_n, dtype=np.float64)
    cur_end = t_prev_end
    for j in range(keep_n):
        t_out[j] = cur_end + gaps[j]
        cur_end = t_out[j] + taus[j]
    return t_out, keep_n


def build_temporal_candidate_batch(
    d_cur: np.ndarray,
    t_cur: np.ndarray,
    dr_cur: np.ndarray,
    m_cur: np.ndarray,
    end_k: int,
    e_tcp_cur: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build [V, n_act, n_fx] joint temporal + dose candidates & early_stop mask [V]."""
    v, _n_fx = d_cur.shape
    n_act = len(ACTION_SPECS)
    d_out = np.repeat(d_cur[:, None, :], n_act, axis=1)
    t_out = np.repeat(t_cur[:, None, :], n_act, axis=1)
    dr_out = np.repeat(dr_cur[:, None, :], n_act, axis=1)
    m_out = np.repeat(m_cur[:, None, :], n_act, axis=1)
    early_ok = e_tcp_cur >= 0.99

    for vi in range(v):
        act_rem = np.where(m_cur[vi, end_k:])[0] + end_k
        if act_rem.size == 0:
            continue
        k_rem = int(act_rem.size)
        prev_idx = int(np.max(np.where(m_cur[vi, :end_k])[0])) if np.any(m_cur[vi, :end_k]) else 0
        t_prev_end = float(t_cur[vi, prev_idx] + d_cur[vi, prev_idx] / max(dr_cur[vi, prev_idx], 1e-6))  # noqa: E501
        d_r = d_cur[vi, act_rem]
        t_r = t_cur[vi, act_rem]
        dr_r = dr_cur[vi, act_rem]
        taus_r = d_r / np.maximum(dr_r, 1e-6)
        gaps_r = np.empty(k_rem, dtype=np.float64)
        gaps_r[0] = max(BASE_MIN_GAP_H, float(t_r[0]) - t_prev_end)
        if k_rem > 1:
            gaps_r[1:] = np.maximum(BASE_MIN_GAP_H, t_r[1:] - (t_r[:-1] + taus_r[:-1]))

        for ai, (_, a_cls, mult) in enumerate(ACTION_SPECS):
            if a_cls == "EARLY_STOP":
                d_out[vi, ai, act_rem] = 0.0
                m_out[vi, ai, act_rem] = False
                continue
            d_scaled = np.clip(np.round((d_r * mult) / 0.25) * 0.25, 0.50, 8.00)
            g_use = gaps_r
            d_cand, dr_cand, idx_cand = d_scaled, dr_r, act_rem
            req_gap = BASE_MIN_GAP_H
            if a_cls == "ACCELERATED_COMPRESSED":
                req_gap = MIN_GAP_H
                g_use = np.maximum(req_gap, gaps_r * 0.80)
            elif a_cls == "EXTENDED_REPAIR_BREAK":
                g_use = np.maximum(req_gap, gaps_r * 1.15)
                g_use[0] += 48.0
            elif a_cls == "HYPOFRACT_FEWER_FX":
                keep_n0 = max(1, round(0.75 * k_rem))
                idx_cand = act_rem[:keep_n0]
                d_cand = np.clip(np.round((d_r[:keep_n0] * mult) / 0.25) * 0.25, 0.50, 8.00)
                dr_cand = dr_r[:keep_n0]
                g_use = np.maximum(req_gap, gaps_r[:keep_n0] * 1.33)
            t_rec, keep_n = _reconstruct_times_from_gaps(t_prev_end, d_cand, dr_cand, g_use, min_gap_h=req_gap)  # noqa: E501
            kept_idx = idx_cand[:keep_n]
            dropped_idx = act_rem[keep_n:] if a_cls != "HYPOFRACT_FEWER_FX" else np.concatenate([idx_cand[keep_n:], act_rem[len(idx_cand):]])  # noqa: E501
            if keep_n > 0:
                d_out[vi, ai, kept_idx] = d_cand[:keep_n]
                t_out[vi, ai, kept_idx] = t_rec
            if dropped_idx.size > 0:
                d_out[vi, ai, dropped_idx] = 0.0
                m_out[vi, ai, dropped_idx] = False
    return d_out, t_out, dr_out, m_out, early_ok


def select_safe_action_with_fallback(
    feas_act: np.ndarray,
    e_tcp: np.ndarray,
    p_comp_pred: np.ndarray,
    comp_std_guard: np.ndarray,
    early_ok: np.ndarray,
    *,
    sched_feas: np.ndarray | None = None,
    oar_ok: np.ndarray | None = None,
    comp_ok: np.ndarray | None = None,
    telemetry_out: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select max E[P+] among guarded-safe actions, or explicit NO_SAFE_FEASIBLE_ACTION."""
    v, n_act = feas_act.shape
    stop_idx = n_act - 1  # EARLY_STOP
    non_esc_idxs = [
        i for i, (_, _, mult) in enumerate(ACTION_SPECS) if i != stop_idx and mult <= 1.0 + 1e-9
    ]
    best_a = np.zeros(v, dtype=np.int64)
    fb_used = np.zeros(v, dtype=bool)
    tel: dict[str, int] = {
        "no_safe_action_count": 0,
        "residual_guard_breach_count": 0,
        "no_sched_feas_halt_count": 0,
        "no_safe_non_worsening_deesc_count": 0,
        "n_all_fail_oar_cap": 0,
        "n_all_fail_comp_guard": 0,
        "n_all_fail_sched_feas": 0,
    }
    for vi in range(v):
        f_row = feas_act[vi].copy()
        if sched_feas is not None:
            f_row &= sched_feas[vi]
        if not early_ok[vi]:
            f_row[stop_idx] = False
        if np.any(f_row):
            sc = np.where(f_row, e_tcp[vi] * (1.0 - p_comp_pred[vi]), -1.0)
            best_a[vi] = int(np.argmax(sc))
            continue

        fb_used[vi] = True
        tel["no_safe_action_count"] += 1
        if oar_ok is not None and not np.any(oar_ok[vi]):
            tel["n_all_fail_oar_cap"] += 1
        if comp_ok is not None and not np.any(comp_ok[vi]):
            tel["n_all_fail_comp_guard"] += 1
        if sched_feas is not None and not np.any(sched_feas[vi]):
            tel["n_all_fail_sched_feas"] += 1

        cand_ne = [i for i in non_esc_idxs if (sched_feas is None or bool(sched_feas[vi, i]))]
        if not cand_ne:
            best_a[vi] = stop_idx
            tel["no_sched_feas_halt_count"] += 1
            continue

        best_ne = min(
            cand_ne,
            key=lambda i: (round(float(p_comp_pred[vi, i]), 9), float(ACTION_SPECS[i][2])),
        )
        best_a[vi] = int(best_ne)
        oar_pass = True if oar_ok is None else bool(oar_ok[vi, best_ne])
        if float(p_comp_pred[vi, best_ne]) <= float(comp_std_guard[vi]) + 1e-9 and oar_pass:
            tel["no_safe_non_worsening_deesc_count"] += 1
        else:
            tel["residual_guard_breach_count"] += 1

    if telemetry_out is not None:
        for k, val in tel.items():
            telemetry_out[k] = telemetry_out.get(k, 0) + val
    return best_a, fb_used
