"""
Clean-Room 6-State Mass-Conservation Structural Prototype (RFIE Protocol v3.4.9a)
================================================================================
IMPORTANT SCOPE & LICENSE DISCLOSURE:
1. This module is an independent clean-room 6-state (viable + doomed across P, I, H)
   mass-conservation and BED3-geometry structural unit test. It is NOT a port of
   anqif/opt_frac@2798c60 (GPL-3.0) and does NOT claim faithful reproduction of
   Fu et al. (2026) TCP values or its ~12% relative TCP gain.
2. Faithful reproduction of Fu et al. (2026) — using the pinned upstream parameters
   (alpha_P=0.305 Gy^-1, alpha/beta=2.8 Gy, OER_I=1.7, OER_H=1.37, initial P/I/H=
   0.50/0.27/0.23, dynamic proliferative fraction, mitotic-survival-dependent doomed
   updates, exact Figure 1(c) dose vector on days [1, 8, 9, 10, 11, 12, 15, 16], and
   published TCP formula) — is a MANDATORY FUTURE PHASE 0 GATE 9 ACCEPTANCE CRITERION
   executed locally via an isolated external GPL-3.0-compatible subprocess boundary
   so zero GPL-3.0 code is linked into the MIT-licensed core RFIE codebase.
"""
import numpy as np


def run_six_state_conservation_prototype(daily_doses, params=None):
    """Verify exact 6-state resource-priority recompartmentalization conservation."""
    p = {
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

    beta_P = p["alpha_P"] / p["ab_T"]
    N_P1 = p["f_P0"] * p["nt"]
    N_I1 = p["f_I0"] * p["nt"]
    N_H1 = p["f_H0"] * p["nt"]

    Pv, Pd = N_P1, 0.0
    Iv, Id = N_I1, 0.0
    Hv, Hd = N_H1, 0.0

    dt_day = 1.0 / 24.0
    r_prolif = (np.log(2.0) / p["T_C_days"]) * p["f_pro_P"]
    r_doomed_clear = (np.log(2.0) / p["T_C_days"]) * p["f_pro_P"] * (1.0 - p["k_m"])
    r_H_loss = np.log(2.0) / p["T_loss_days"]

    def recompartmentalize(pv, pd, iv, id_, hv, hd):
        p_tot = pv + pd
        if p_tot < N_P1 and (iv + id_) > 0.0:
            need = min(N_P1 - p_tot, iv + id_)
            fv = iv / (iv + id_)
            pv += need * fv; pd += need * (1.0 - fv)
            iv -= need * fv; id_ -= need * (1.0 - fv)
        p_tot = pv + pd
        if p_tot < N_P1 and (hv + hd) > 0.0:
            need = min(N_P1 - p_tot, hv + hd)
            fv = hv / (hv + hd)
            pv += need * fv; pd += need * (1.0 - fv)
            hv -= need * fv; hd -= need * (1.0 - fv)
        i_tot = iv + id_
        if i_tot < N_I1 and (hv + hd) > 0.0:
            need = min(N_I1 - i_tot, hv + hd)
            fv = hv / (hv + hd)
            iv += need * fv; id_ += need * (1.0 - fv)
            hv -= need * fv; hd -= need * (1.0 - fv)
        p_tot = pv + pd
        if p_tot > N_P1:
            ex = p_tot - N_P1
            fv = pv / p_tot
            pv -= ex * fv; pd -= ex * (1.0 - fv)
            iv += ex * fv; id_ += ex * (1.0 - fv)
        i_tot = iv + id_
        if i_tot > N_I1:
            ex = i_tot - N_I1
            fv = iv / i_tot
            iv -= ex * fv; id_ -= ex * (1.0 - fv)
            hv += ex * fv; hd += ex * (1.0 - fv)
        return max(0.0, pv), max(0.0, pd), max(0.0, iv), max(0.0, id_), max(0.0, hv), max(0.0, hd)

    max_recomp_cons_err = 0.0
    for d in daily_doses:
        d = float(d)
        if d > 0.0:
            sf_P = np.exp(-(p["alpha_P"] * d + beta_P * d**2))
            sf_I = np.exp(-((p["alpha_P"] / p["oer_I"]) * d + (beta_P / p["oer_I"]**2) * d**2))
            sf_H = np.exp(-((p["alpha_P"] / p["oer_H"]) * d + (beta_P / p["oer_H"]**2) * d**2))
            Pd += Pv * (1.0 - sf_P); Pv *= sf_P
            Id += Iv * (1.0 - sf_I); Iv *= sf_I
            Hd += Hv * (1.0 - sf_H); Hv *= sf_H
        for _ in range(24):
            Pv *= np.exp(r_prolif * dt_day)
            Pd *= np.exp(-r_doomed_clear * dt_day)
            Hv *= np.exp(-r_H_loss * dt_day)
            Hd *= np.exp(-r_H_loss * dt_day)
            tot_b = Pv + Pd + Iv + Id + Hv + Hd
            Pv, Pd, Iv, Id, Hv, Hd = recompartmentalize(Pv, Pd, Iv, Id, Hv, Hd)
            tot_a = Pv + Pd + Iv + Id + Hv + Hd
            max_recomp_cons_err = max(max_recomp_cons_err, abs(tot_a - tot_b) / max(1.0, tot_b))

    bed3 = float(np.sum(daily_doses) + np.sum(np.square(daily_doses)) / 3.0)
    nonzero_days = [int(i + 1) for i, d in enumerate(daily_doses) if float(d) > 0.0]
    return {
        "prototype_status": "STRUCTURAL_CONSERVATION_PROTOTYPE_ONLY_NOT_FAITHFUL_FU_REPLICATION",
        "BED3_Gy": bed3,
        "non_zero_days_1indexed": nonzero_days,
        "non_zero_fraction_count": len(nonzero_days),
        "n_viable_end_prototype": float(Pv + Iv + Hv),
        "max_recomp_conservation_rel_err": float(max_recomp_cons_err),
    }
