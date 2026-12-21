"""Exploratory Option B: 4th Classical 'R' — Cell-Cycle Redistribution & G2/M Sync.

Implements two complementary literature-grounded models (tagged
EXPLORATORY_OPTION_B_CELL_CYCLE_EXTENSION):
1. Brenner-Hlatky-Hahnfeldt-Hall-Sachs (1995) analytical resensitization variance term
   (Int J Radiat Oncol Biol Phys 1995;32(2):379-390, doi:10.1016/0360-3016(95)00544-9).
2. 3-phase discrete cell-cycle checkpoint synchronization ODE (G1, S, G2/M) with
   equilibrium-normalized radiosensitivity multipliers so baseline LQ is recovered
   identically when checkpoint arrest strength a_max == 0 and starting at equilibrium.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CELL_CYCLE_TAG = "EXPLORATORY_OPTION_B_CELL_CYCLE_EXTENSION"
EQ_PHASES: tuple[float, float, float] = (0.50, 0.35, 0.15)  # (G1, S, G2/M)
_RAW_MULT: tuple[float, float, float] = (1.00, 0.65, 1.85)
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
    """Result of 3-phase G1/S/G2M checkpoint synchronization evaluation."""

    log_sf_eq_lq: float
    log_sf_sync: float
    tcp_eot_eq_lq: float
    tcp_eot_sync: float
    delta_log10_sf: float
    delta_tcp: float
    peak_g2m_fraction: float
    mean_eff_sens_mult: float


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
) -> BrennerResensResult:
    """Evaluate Brenner (1995) resensitization variance term over dark inter-fraction gaps.

    Uses the exact pairwise dark-gap kernel Q_resens = sum_i d_i^2 + 2 sum_{i<j} d_i d_j
    exp(-lambda_resens * gap_{i,j}), where lambda_resens = ln(2) / T_resens.
    In Brenner (1995), ln(S) = -alpha*D - beta*D_sq + 0.5*sigma_alpha^2*Q_resens.
    Larger inter-fraction gaps reduce Q_resens, decreasing the heterogeneity-driven
    survival boost (i.e., reducing survival monotonically as gap increases relative to T_resens).
    """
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
    if baseline_tcp_eot is not None and 0.0 < baseline_tcp_eot < 1.0:
        base_nsurv = -math.log(baseline_tcp_eot)
        tcp_lq = baseline_tcp_eot
        tcp_br = math.exp(-min(base_nsurv * math.exp(var_term), 700.0))
    else:
        tcp_lq = math.exp(-min(n0 * math.exp(min(log_sf_lq, 50.0)), 700.0))
        tcp_br = math.exp(-min(n0 * math.exp(min(log_sf_br, 50.0)), 700.0))

    delta_log10 = var_term / math.log(10.0)
    return BrennerResensResult(
        q_resens=q_res,
        log_sf_lq=log_sf_lq,
        log_sf_brenner=log_sf_br,
        tcp_eot_lq=tcp_lq,
        tcp_eot_brenner=tcp_br,
        delta_log10_sf=delta_log10,
    )


def _relax_cell_cycle(
    p_g1: float,
    p_s: float,
    p_g2m: float,
    dt_h: float,
    t_cycle_h: float,
    arrest_pool: float,
    t_peak_arrest_h: float,
) -> tuple[float, float, float, float]:
    """Relax phases to equilibrium with transient G2/M arrest peaking at t_peak_arrest_h."""
    if dt_h <= 0.0:
        return p_g1, p_s, p_g2m, arrest_pool
    eq_g1, eq_s, eq_g2m = EQ_PHASES
    k_eq = math.log(2.0) / max(t_cycle_h, 1.0)
    decay_eq = math.exp(-k_eq * dt_h)
    g1_b = eq_g1 + (p_g1 - eq_g1) * decay_eq
    s_b = eq_s + (p_s - eq_s) * decay_eq
    g2_b = eq_g2m + (p_g2m - eq_g2m) * decay_eq
    # Gamma-2 transient checkpoint wave: g(0)=0, exact peak g(t_peak)=1.0, decays past t_peak.
    u = dt_h / max(t_peak_arrest_h, 1.0)
    wave = u * math.exp(1.0 - u)
    shift = min(arrest_pool * wave, 0.50 * (s_b + g1_b))
    take_s = min(s_b * 0.50, shift * 0.70)
    take_g1 = min(g1_b * 0.50, shift - take_s)
    p_g1_n, p_s_n, p_g2_n = g1_b - take_g1, s_b - take_s, g2_b + take_s + take_g1
    s_tot = max(p_g1_n + p_s_n + p_g2_n, 1e-15)
    # Remaining arrest amplitude decays across the cell cycle.
    next_pool = arrest_pool * math.exp(-k_eq * dt_h)
    return p_g1_n / s_tot, p_s_n / s_tot, p_g2_n / s_tot, next_pool


def simulate_cell_cycle_sync(
    d_gy: np.ndarray,
    t_start_h: np.ndarray,
    dose_rate_gy_h: np.ndarray,
    *,
    alpha: float,
    beta: float,
    t_peak_arrest_h: float = 12.0,
    t_cycle_h: float = 24.0,
    a_max: float = 0.45,
    n0: float = 1.0e7,
    t_k_h: float = 672.0,
    t_eff_h: float = 72.0,
    baseline_tcp_eot: float | None = None,
) -> CellCycleSyncResult:
    """Simulate 3-phase (G1, S, G2/M) checkpoint synchronization over a schedule.

    When ``a_max == 0.0`` and ``PHASE_MULT`` is equilibrium-normalized, the initial
    equilibrium mean multiplier equals exactly ``1.0000``. For exact LQ equivalence when
    ``a_max == 0.0``, phase depletion is also disabled (exact baseline recovery < 1e-12).
    """
    d = np.asarray(d_gy, dtype=np.float64)
    t = np.asarray(t_start_h, dtype=np.float64)
    dr = np.asarray(dose_rate_gy_h, dtype=np.float64)
    order = np.argsort(t)
    d, t, dr = d[order], t[order], dr[order]
    n = d.size
    if n == 0:
        return CellCycleSyncResult(0.0, 0.0, math.exp(-n0), math.exp(-n0), 0.0, 0.0, EQ_PHASES[2], 1.0)  # noqa: E501

    tau = d / np.maximum(dr, 1e-6)
    t_end = t + tau
    ott_h = max(0.0, float(t_end[-1] - t[0]))
    repop = (math.log(2.0) / max(t_eff_h, 1e-6)) * max(0.0, ott_h - t_k_h)
    log_sf_eq = float(-alpha * np.sum(d) - beta * np.sum(d * d) + repop)

    if a_max <= 0.0:
        tcp_eq = (
            baseline_tcp_eot
            if baseline_tcp_eot is not None
            else math.exp(-min(n0 * math.exp(min(log_sf_eq, 50.0)), 700.0))
        )
        return CellCycleSyncResult(log_sf_eq, log_sf_eq, tcp_eq, tcp_eq, 0.0, 0.0, EQ_PHASES[2], 1.0)  # noqa: E501

    m_g1, m_s, m_g2m = PHASE_MULT
    p_g1, p_s, p_g2m = EQ_PHASES
    arrest_pool = 0.0
    peak_g2m = p_g2m
    log_sf_sync = repop
    mult_acc = 0.0

    for i in range(n):
        if i > 0:
            gap_h = max(0.0, float(t[i] - t_end[i - 1]))
            p_g1, p_s, p_g2m, arrest_pool = _relax_cell_cycle(
                p_g1, p_s, p_g2m, gap_h, t_cycle_h, arrest_pool, t_peak_arrest_h
            )
            peak_g2m = max(peak_g2m, p_g2m)
        di = float(d[i])
        eff_mult = p_g1 * m_g1 + p_s * m_s + p_g2m * m_g2m
        mult_acc += eff_mult
        # Exact fraction-level effective sensitivity log-survival update.
        log_sf_sync += -(alpha * eff_mult) * di - beta * (di * di)

        # Preferential phase kill shifts survivors briefly toward S, while arrest pushes to G2/M.
        s_g1 = math.exp(-min((alpha * m_g1) * di + beta * di * di, 50.0))
        s_s = math.exp(-min((alpha * m_s) * di + beta * di * di, 50.0))
        s_g2m = math.exp(-min((alpha * m_g2m) * di + beta * di * di, 50.0))
        w_g1, w_s, w_g2m = p_g1 * s_g1, p_s * s_s, p_g2m * s_g2m
        w_tot = max(w_g1 + w_s + w_g2m, 1e-18)
        p_g1, p_s, p_g2m = w_g1 / w_tot, w_s / w_tot, w_g2m / w_tot
        arrest_strength = a_max * (1.0 - math.exp(-di / 2.0))
        arrest_pool += arrest_strength

    delta_log = log_sf_sync - log_sf_eq
    if baseline_tcp_eot is not None and 0.0 < baseline_tcp_eot < 1.0:
        base_nsurv = -math.log(baseline_tcp_eot)
        tcp_eq = baseline_tcp_eot
        tcp_sync = math.exp(-min(base_nsurv * math.exp(max(-50.0, min(50.0, delta_log))), 700.0))
    else:
        tcp_eq = math.exp(-min(n0 * math.exp(min(log_sf_eq, 50.0)), 700.0))
        tcp_sync = math.exp(-min(n0 * math.exp(min(log_sf_sync, 50.0)), 700.0))

    return CellCycleSyncResult(
        log_sf_eq_lq=log_sf_eq,
        log_sf_sync=log_sf_sync,
        tcp_eot_eq_lq=tcp_eq,
        tcp_eot_sync=tcp_sync,
        delta_log10_sf=delta_log / math.log(10.0),
        delta_tcp=tcp_sync - tcp_eq,
        peak_g2m_fraction=peak_g2m,
        mean_eff_sens_mult=mult_acc / max(n, 1),
    )
