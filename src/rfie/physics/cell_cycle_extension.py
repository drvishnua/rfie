"""Exploratory Option B: 4th Classical 'R' — 3-Compartment G1/S/G2M Cell-Cycle ODE.

Implements two complementary literature-grounded models (tagged
EXPLORATORY_OPTION_B_CELL_CYCLE_EXTENSION):
1. Brenner-Hlatky-Hahnfeldt-Hall-Sachs (1995) analytical resensitization variance term
   (Int J Radiat Oncol Biol Phys 1995;32(2):379-390, doi:10.1016/0360-3016(95)00544-9).
2. True 3-compartment mechanistic cell-cycle ODE (G1, S, G2/M) with preferential survival
   selection, radiation-induced G2/M mitotic block, desynchronization damping, and a
   24-hour clinical baseline anchor so delta_log_kill_vs_24h(24 h) == 0.0 identically.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CELL_CYCLE_TAG = "EXPLORATORY_OPTION_B_CELL_CYCLE_EXTENSION"
EQ_PHASES: tuple[float, float, float] = (0.50, 0.35, 0.15)  # (G1, S, G2/M)
_RAW_MULT: tuple[float, float, float] = (1.00, 0.70, 1.70)
_EQ_MEAN_RAW: float = sum(p * m for p, m in zip(EQ_PHASES, _RAW_MULT, strict=True))
PHASE_MULT: tuple[float, float, float] = (
    _RAW_MULT[0] / _EQ_MEAN_RAW,
    _RAW_MULT[1] / _EQ_MEAN_RAW,
    _RAW_MULT[2] / _EQ_MEAN_RAW,
)


@dataclass(frozen=True)
class BrennerResensResult:
    """Result of Brenner (1995) analytical resensitization evaluation."""

    q_resens: float
    log_sf_lq: float
    log_sf_brenner: float
    tcp_eot_lq: float
    tcp_eot_brenner: float
    delta_log10_sf: float


@dataclass(frozen=True)
class CellCycleSyncResult:
    """Result of 24h-anchored 3-compartment (G1/S/G2M) cell-cycle ODE evaluation."""

    log_kill_3comp: float
    log_kill_24h_ref: float
    delta_log_kill_vs_24h: float
    delta_log10_sf: float
    tcp_eot_eq_lq: float
    tcp_eot_sync: float
    delta_tcp: float
    peak_g2m_fraction: float
    mean_eff_sens_mult: float
    max_pre_clip_negative: float = 0.0
    max_mass_drift: float = 0.0


def compute_brenner_resensitization(
    d_gy: np.ndarray,
    t_start_h: np.ndarray,
    dose_rate_gy_h: np.ndarray,
    *,
    alpha: float,
    beta: float,
    t_resens_h: float = 12.0,
    sigma_alpha_rel: float = 0.25,
    n0: float = 1.0e7,
    t_k_h: float = 672.0,
    t_eff_h: float = 72.0,
    baseline_tcp_eot: float | None = None,
    baseline_log_nsurv: float | None = None,
) -> BrennerResensResult:
    """Evaluate Brenner (1995) resensitization variance term over dark inter-fraction gaps."""
    d = np.asarray(d_gy, dtype=np.float64)
    t = np.asarray(t_start_h, dtype=np.float64)
    dr = np.asarray(dose_rate_gy_h, dtype=np.float64)
    order = np.argsort(t)
    d, t, dr = d[order], t[order], dr[order]
    n = d.size
    if n == 0:
        return BrennerResensResult(0.0, 0.0, 0.0, math.exp(-n0), math.exp(-n0), 0.0)

    tau = d / np.maximum(dr, 1e-6)
    t_end = t + tau
    lam = math.log(2.0) / max(t_resens_h, 1e-6)
    q_res = float(np.sum(d * d))
    for i in range(n):
        for j in range(i + 1, n):
            gap_ij = max(0.0, float(t[j] - t_end[i]))
            q_res += 2.0 * float(d[i] * d[j]) * math.exp(-lam * gap_ij)

    d_tot = float(np.sum(d))
    d_sq = float(np.sum(d * d))
    ott_h = max(0.0, float(t_end[-1] - t[0]))
    repop = (math.log(2.0) / max(t_eff_h, 1e-6)) * max(0.0, ott_h - t_k_h)
    sigma_a = float(sigma_alpha_rel) * float(alpha)
    var_term = 0.5 * (sigma_a ** 2) * q_res

    log_sf_lq = -alpha * d_tot - beta * d_sq + repop
    log_sf_br = log_sf_lq + var_term
    if baseline_log_nsurv is not None and math.isfinite(baseline_log_nsurv):
        tcp_lq = math.exp(-min(math.exp(min(baseline_log_nsurv, 50.0)), 700.0))
        tcp_br = math.exp(-min(math.exp(min(baseline_log_nsurv + var_term, 50.0)), 700.0))
    elif baseline_tcp_eot is not None and 0.0 < baseline_tcp_eot < 1.0:
        base_nsurv = -math.log(baseline_tcp_eot)
        tcp_lq = baseline_tcp_eot
        tcp_br = math.exp(-min(base_nsurv * math.exp(var_term), 700.0))
    else:
        tcp_lq = math.exp(-min(n0 * math.exp(min(log_sf_lq, 50.0)), 700.0))
        tcp_br = math.exp(-min(n0 * math.exp(min(log_sf_br, 50.0)), 700.0))

    return BrennerResensResult(
        q_resens=q_res,
        log_sf_lq=log_sf_lq,
        log_sf_brenner=log_sf_br,
        tcp_eot_lq=tcp_lq,
        tcp_eot_brenner=tcp_br,
        delta_log10_sf=var_term / math.log(10.0),
    )


def _integrate_gap_rk4(
    p0: float,
    p1: float,
    p2: float,
    dt_h: float,
    *,
    k0: float,
    k1: float,
    k2: float,
    t_cycle_h: float,
    b_arrest: float,
    d_prev: float,
    tau_block_h: float,
    step_h: float = 0.25,
) -> tuple[float, float, float, float, float, float]:
    """Integrate 3-compartment G1/S/G2M ODE over gap dt_h with step_h RK4 steps."""
    if dt_h <= 0.0:
        return p0, p1, p2, p2, 0.0, 0.0
    eq0, eq1, eq2 = EQ_PHASES
    inv_tc = 1.0 / max(t_cycle_h, 1.0)
    block_amp = max(b_arrest, 0.0) * (1.0 - math.exp(-max(d_prev, 0.0) / 2.0))
    inv_tb = 1.0 / max(tau_block_h, 1e-6)
    n_steps = max(1, math.ceil(dt_h / max(step_h, 1e-4)))
    h = dt_h / float(n_steps)
    peak_g2m = p2
    max_neg = 0.0
    max_drift = 0.0

    def _rhs(t_loc: float, y0: float, y1: float, y2: float) -> tuple[float, float, float]:
        k3_eff = k2 / (1.0 + block_amp * math.exp(-t_loc * inv_tb))
        d0 = k3_eff * y2 - k0 * y0 + (eq0 - y0) * inv_tc
        d1 = k0 * y0 - k1 * y1 + (eq1 - y1) * inv_tc
        d2 = k1 * y1 - k3_eff * y2 + (eq2 - y2) * inv_tc
        return d0, d1, d2

    t_cur = 0.0
    for _ in range(n_steps):
        a0, a1, a2 = _rhs(t_cur, p0, p1, p2)
        b0, b1, b2 = _rhs(t_cur + 0.5 * h, p0 + 0.5 * h * a0, p1 + 0.5 * h * a1, p2 + 0.5 * h * a2)
        c0, c1, c2 = _rhs(t_cur + 0.5 * h, p0 + 0.5 * h * b0, p1 + 0.5 * h * b1, p2 + 0.5 * h * b2)
        e0, e1, e2 = _rhs(t_cur + h, p0 + h * c0, p1 + h * c1, p2 + h * c2)
        p0 += (h / 6.0) * (a0 + 2.0 * b0 + 2.0 * c0 + e0)
        p1 += (h / 6.0) * (a1 + 2.0 * b1 + 2.0 * c1 + e1)
        p2 += (h / 6.0) * (a2 + 2.0 * b2 + 2.0 * c2 + e2)
        max_neg = max(max_neg, -min(p0, p1, p2, 0.0))
        max_drift = max(max_drift, abs((p0 + p1 + p2) - 1.0))
        p0, p1, p2 = max(p0, 0.0), max(p1, 0.0), max(p2, 0.0)
        s = max(p0 + p1 + p2, 1e-18)
        p0, p1, p2 = p0 / s, p1 / s, p2 / s
        if p2 > peak_g2m:
            peak_g2m = p2
        t_cur += h
    return p0, p1, p2, peak_g2m, max_neg, max_drift


def _run_3comp_raw(
    d: np.ndarray,
    gaps_h: np.ndarray,
    *,
    alpha: float,
    beta: float,
    t_cycle_h: float,
    b_arrest: float,
    tau_block_h: float,
    step_h: float = 0.25,
) -> tuple[float, float, float, float, float]:
    """Return (total_log_kill, peak_g2m, mean_eff_sens_mult, max_neg, max_mass_drift)."""
    m0, m1, m2 = PHASE_MULT
    p0, p1, p2 = EQ_PHASES
    k0 = (1.0 / max(t_cycle_h, 1.0)) / EQ_PHASES[0]
    k1 = (1.0 / max(t_cycle_h, 1.0)) / EQ_PHASES[1]
    k2 = (1.0 / max(t_cycle_h, 1.0)) / EQ_PHASES[2]
    total_kill = 0.0
    peak_g2m = p2
    mult_acc = 0.0
    max_neg = 0.0
    max_drift = 0.0

    for i in range(d.size):
        if i > 0:
            p0, p1, p2, pg, mn, md = _integrate_gap_rk4(
                p0, p1, p2, float(gaps_h[i - 1]),
                k0=k0, k1=k1, k2=k2, t_cycle_h=t_cycle_h,
                b_arrest=b_arrest, d_prev=float(d[i - 1]), tau_block_h=tau_block_h, step_h=step_h,
            )
            peak_g2m = max(peak_g2m, pg)
            max_neg = max(max_neg, mn)
            max_drift = max(max_drift, md)
        di = float(d[i])
        l_base = max(0.0, alpha * di + beta * di * di)
        mult_acc += p0 * m0 + p1 * m1 + p2 * m2
        s0 = math.exp(-min(m0 * l_base, 700.0))
        s1 = math.exp(-min(m1 * l_base, 700.0))
        s2 = math.exp(-min(m2 * l_base, 700.0))
        sf_cc = max(p0 * s0 + p1 * s1 + p2 * s2, 1e-300)
        total_kill += -math.log(sf_cc)
        p0, p1, p2 = (p0 * s0) / sf_cc, (p1 * s1) / sf_cc, (p2 * s2) / sf_cc
    return total_kill, peak_g2m, mult_acc / max(d.size, 1), max_neg, max_drift


def simulate_cell_cycle_sync(
    d_gy: np.ndarray,
    t_start_h: np.ndarray,
    dose_rate_gy_h: np.ndarray,
    *,
    alpha: float,
    beta: float,
    t_cycle_h: float = 24.0,
    b_arrest: float = 1.8,
    tau_block_h: float = 8.0,
    n0: float = 1.0e7,
    t_k_h: float = 672.0,
    t_eff_h: float = 72.0,
    baseline_tcp_eot: float | None = None,
    baseline_log_nsurv: float | None = None,
) -> CellCycleSyncResult:
    """Evaluate 24h-anchored 3-compartment G1/S/G2M synchronization ODE."""
    d = np.asarray(d_gy, dtype=np.float64)
    t = np.asarray(t_start_h, dtype=np.float64)
    dr = np.asarray(dose_rate_gy_h, dtype=np.float64)
    if t.size > 1 and np.any(np.diff(t) < 0.0):
        raise ValueError("starts_h must be sorted non-decreasing (m-01)")
    n = d.size
    if n == 0:
        tcp0 = math.exp(-n0)
        return CellCycleSyncResult(0.0, 0.0, 0.0, 0.0, tcp0, tcp0, 0.0, EQ_PHASES[2], 1.0)

    tau = d / np.maximum(dr, 1e-6)
    t_end = t + tau
    gaps = np.maximum(0.0, t[1:] - t_end[:-1]) if n > 1 else np.zeros(0, dtype=np.float64)
    gaps_24 = np.full(max(0, n - 1), 24.0, dtype=np.float64)

    l_3c, peak_g2m, mean_mult, max_neg, max_drift = _run_3comp_raw(
        d, gaps, alpha=alpha, beta=beta, t_cycle_h=t_cycle_h,
        b_arrest=b_arrest, tau_block_h=tau_block_h,
    )
    l_24, _, _, _, _ = _run_3comp_raw(
        d, gaps_24, alpha=alpha, beta=beta, t_cycle_h=t_cycle_h,
        b_arrest=b_arrest, tau_block_h=tau_block_h,
    )
    delta_kill = 0.0 if (n > 1 and np.allclose(gaps, 24.0, rtol=0.0, atol=1e-9)) else (l_3c - l_24)

    ott_h = max(0.0, float(t_end[-1] - t[0]))
    repop = (math.log(2.0) / max(t_eff_h, 1e-6)) * max(0.0, ott_h - t_k_h)
    log_sf_eq = float(-alpha * np.sum(d) - beta * np.sum(d * d) + repop)
    if baseline_log_nsurv is not None and math.isfinite(baseline_log_nsurv):
        d_clamped = max(-50.0, min(50.0, delta_kill))
        tcp_eq = math.exp(-min(math.exp(min(baseline_log_nsurv, 50.0)), 700.0))
        tcp_sync = math.exp(-min(math.exp(min(baseline_log_nsurv - d_clamped, 50.0)), 700.0))
    elif baseline_tcp_eot is not None and 0.0 < baseline_tcp_eot < 1.0:
        base_nsurv = -math.log(baseline_tcp_eot)
        tcp_eq = baseline_tcp_eot
        tcp_sync = math.exp(-min(base_nsurv * math.exp(-max(-50.0, min(50.0, delta_kill))), 700.0))
    else:
        tcp_eq = math.exp(-min(n0 * math.exp(min(log_sf_eq, 50.0)), 700.0))
        tcp_sync = math.exp(-min(n0 * math.exp(min(log_sf_eq - delta_kill, 50.0)), 700.0))

    return CellCycleSyncResult(
        log_kill_3comp=l_3c,
        log_kill_24h_ref=l_24,
        delta_log_kill_vs_24h=delta_kill,
        delta_log10_sf=-delta_kill / math.log(10.0),
        tcp_eot_eq_lq=tcp_eq,
        tcp_eot_sync=tcp_sync,
        delta_tcp=tcp_sync - tcp_eq,
        peak_g2m_fraction=peak_g2m,
        mean_eff_sens_mult=mean_mult,
        max_pre_clip_negative=max_neg,
        max_mass_drift=max_drift,
    )
