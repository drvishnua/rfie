"""Clean-Room 6-State Mass-Conservation Structural Prototype (RFIE Protocol v3.4.9a).

IMPORTANT SCOPE & LICENSE DISCLOSURE:
1. This module is an independent clean-room 6-state (viable + doomed across P, I, H)
   mass-conservation and BED3-geometry structural unit test. It is NOT a port of
   anqif/opt_frac@2798c60 (GPL-3.0) and does NOT claim faithful reproduction of
   Fu et al. (2026) TCP values or its ~12% relative TCP gain.
2. Faithful reproduction of Fu et al. (2026) — using the pinned upstream parameters —
   is a mandatory future Phase 0 Gate 9 acceptance criterion executed locally via an
   isolated external GPL-3.0 subprocess boundary so zero GPL-3.0 code is linked into
   the MIT-licensed core RFIE codebase.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _recompartmentalize(
    pv: float,
    pd: float,
    iv: float,
    id_: float,
    hv: float,
    hd: float,
    n_p1: float,
    n_i1: float,
) -> tuple[float, float, float, float, float, float]:
    """Rebalance viable and doomed P/I/H cells while conserving total mass."""
    p_tot = pv + pd
    if p_tot < n_p1 and (iv + id_) > 0.0:
        need = min(n_p1 - p_tot, iv + id_)
        fv = iv / (iv + id_)
        pv += need * fv
        pd += need * (1.0 - fv)
        iv -= need * fv
        id_ -= need * (1.0 - fv)

    p_tot = pv + pd
    if p_tot < n_p1 and (hv + hd) > 0.0:
        need = min(n_p1 - p_tot, hv + hd)
        fv = hv / (hv + hd)
        pv += need * fv
        pd += need * (1.0 - fv)
        hv -= need * fv
        hd -= need * (1.0 - fv)

    i_tot = iv + id_
    if i_tot < n_i1 and (hv + hd) > 0.0:
        need = min(n_i1 - i_tot, hv + hd)
        fv = hv / (hv + hd)
        iv += need * fv
        id_ += need * (1.0 - fv)
        hv -= need * fv
        hd -= need * (1.0 - fv)

    p_tot = pv + pd
    if p_tot > n_p1:
        ex = p_tot - n_p1
        fv = pv / p_tot
        pv -= ex * fv
        pd -= ex * (1.0 - fv)
        iv += ex * fv
        id_ += ex * (1.0 - fv)

    i_tot = iv + id_
    if i_tot > n_i1:
        ex = i_tot - n_i1
        fv = iv / i_tot
        iv -= ex * fv
        id_ -= ex * (1.0 - fv)
        hv += ex * fv
        hd += ex * (1.0 - fv)

    return (
        max(0.0, pv),
        max(0.0, pd),
        max(0.0, iv),
        max(0.0, id_),
        max(0.0, hv),
        max(0.0, hd),
    )


def run_six_state_conservation_prototype(
    daily_doses: Sequence[float] | NDArray[np.float64],
    params: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Verify exact 6-state resource-priority recompartmentalization conservation."""
    p: dict[str, float] = {
        "nt": 6.4e7,
        "f_P0": 0.50,
        "f_I0": 0.27,
        "f_H0": 0.23,
        "alpha_P": 0.305,
        "ab_T": 2.8,
        "oer_I": 1.7,
        "oer_H": 1.37,
        "T_C_days": 2.0,
        "T_loss_days": 2.0,
        "k_m": 0.30,
        "f_pro_P": 0.50,
    }
    if params:
        p.update(params)

    beta_p = p["alpha_P"] / p["ab_T"]
    n_p1 = p["f_P0"] * p["nt"]
    n_i1 = p["f_I0"] * p["nt"]
    n_h1 = p["f_H0"] * p["nt"]

    pv, pd = n_p1, 0.0
    iv, id_ = n_i1, 0.0
    hv, hd = n_h1, 0.0

    dt_day = 1.0 / 24.0
    r_prolif = float(np.log(2.0) / p["T_C_days"]) * p["f_pro_P"]
    r_doomed_clear = float(np.log(2.0) / p["T_C_days"]) * p["f_pro_P"] * (1.0 - p["k_m"])
    r_h_loss = float(np.log(2.0) / p["T_loss_days"])

    max_recomp_cons_err = 0.0
    for d_raw in daily_doses:
        d = float(d_raw)
        if d > 0.0:
            sf_p = float(np.exp(-(p["alpha_P"] * d + beta_p * d**2)))
            sf_i = float(
                np.exp(-((p["alpha_P"] / p["oer_I"]) * d + (beta_p / p["oer_I"] ** 2) * d**2))
            )
            sf_h = float(
                np.exp(-((p["alpha_P"] / p["oer_H"]) * d + (beta_p / p["oer_H"] ** 2) * d**2))
            )
            pd += pv * (1.0 - sf_p)
            pv *= sf_p
            id_ += iv * (1.0 - sf_i)
            iv *= sf_i
            hd += hv * (1.0 - sf_h)
            hv *= sf_h
        for _ in range(24):
            pv *= float(np.exp(r_prolif * dt_day))
            pd *= float(np.exp(-r_doomed_clear * dt_day))
            hv *= float(np.exp(-r_h_loss * dt_day))
            hd *= float(np.exp(-r_h_loss * dt_day))
            tot_b = pv + pd + iv + id_ + hv + hd
            pv, pd, iv, id_, hv, hd = _recompartmentalize(
                pv, pd, iv, id_, hv, hd, n_p1, n_i1
            )
            tot_a = pv + pd + iv + id_ + hv + hd
            max_recomp_cons_err = max(max_recomp_cons_err, abs(tot_a - tot_b) / max(1.0, tot_b))

    dose_arr = np.asarray(daily_doses, dtype=np.float64)
    bed3 = float(np.sum(dose_arr) + np.sum(np.square(dose_arr)) / 3.0)
    nonzero_days = [int(i + 1) for i, d in enumerate(daily_doses) if float(d) > 0.0]
    return {
        "prototype_status": "STRUCTURAL_CONSERVATION_PROTOTYPE_ONLY_NOT_FAITHFUL_FU_REPLICATION",
        "BED3_Gy": bed3,
        "non_zero_days_1indexed": nonzero_days,
        "non_zero_fraction_count": len(nonzero_days),
        "n_viable_end_prototype": float(pv + iv + hv),
        "max_recomp_conservation_rel_err": float(max_recomp_cons_err),
    }
