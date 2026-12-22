"""Bounded numerical constrained-supremum audit for multi-stratum MaxSafe variance (M-05).

Provides an explicit empirical diagnostic comparing the MaxSafe Tango plug-in heuristic
max(var_strat, var_pooled) against a bounded grid search over feasible stratum nuisance
vectors satisfying sum_g w_g * d_g = d0. Explicitly NOT an analytical supremum proof.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _tango_stratum_var(f10: float, f01: float, d0: float, n_s: float) -> float:
    fp = f10 if d0 >= 0.0 else f01
    fn = f01 if d0 >= 0.0 else f10
    ad0 = abs(d0)
    b = -fp - fn + (2.0 - fp + fn) * ad0
    c = -fn * ad0 * (1.0 - ad0)
    disc = float(np.sqrt(max(0.0, b * b - 8.0 * c)))
    q_neg = float(np.clip((-b + disc) / 4.0, 0.0, 1.0 - ad0))
    return max(1e-12, (2.0 * q_neg + ad0 * (1.0 - ad0)) / n_s)


def numerical_multistratum_sup_var(
    strata_n: NDArray[np.int64],
    d0: float = 0.02,
    *,
    p_disc_cap: float = 0.25,
    n_grid: int = 15,
) -> dict[str, float]:
    """Bounded numerical check of MaxSafe plug-in variance vs constrained true variance."""
    sn = np.asarray(strata_n, dtype=np.float64)
    if sn.size != 3:
        raise ValueError("Bounded 3-stratum audit expects exactly 3 strata")
    w = sn / float(np.sum(sn))
    max_true_var = 0.0
    max_ratio_true_over_plugin = 0.0
    d_grid = np.linspace(-0.08, 0.12, n_grid)
    q_grid = np.linspace(0.0, p_disc_cap / 2.0, 5)
    n_eval = 0
    for d1 in d_grid:
        for d2 in d_grid:
            d3 = (d0 - w[0] * d1 - w[1] * d2) / w[2]
            if not (-0.15 <= d3 <= 0.25):
                continue
            ds = (float(d1), float(d2), float(d3))
            for q0 in q_grid:
                f10s, f01s = [], []
                ok = True
                for dg in ds:
                    f10 = max(dg, 0.0) + float(q0)
                    f01 = max(-dg, 0.0) + float(q0)
                    if f10 + f01 > 1.0:
                        ok = False
                        break
                    f10s.append(f10)
                    f01s.append(f01)
                if not ok:
                    continue
                v_true = float(sum((w[g] ** 2) * (f10s[g] + f01s[g] - ds[g] ** 2) / sn[g] for g in range(3)))  # noqa: E501
                v_strat = float(sum((w[g] ** 2) * _tango_stratum_var(f10s[g], f01s[g], ds[g], sn[g]) for g in range(3)))  # noqa: E501
                v_pool = _tango_stratum_var(
                    float(sum(w[g] * f10s[g] for g in range(3))),
                    float(sum(w[g] * f01s[g] for g in range(3))),
                    d0, float(np.sum(sn)),
                )
                v_plugin = max(v_strat, v_pool)
                max_true_var = max(max_true_var, v_true)
                max_ratio_true_over_plugin = max(max_ratio_true_over_plugin, v_true / max(v_plugin, 1e-12))  # noqa: E501
                n_eval += 1
    return {
        "n_feasible_grid_points": float(n_eval),
        "max_true_constrained_var": max_true_var,
        "max_ratio_true_over_maxsafe_plugin": round(max_ratio_true_over_plugin, 4),
    }
