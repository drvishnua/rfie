#!/usr/bin/env python3
"""
RFIE Protocol v3.4.9a — Standalone Pre-Registration Numerical Verification Suite (7 CPU Float64 Gates)
Runs directly from a fresh ZIP extraction via `python verify_rfie_v3_4_9a.py` with zero manual setup.
Supports optional `--gate <1..7>` flag for individual gate execution and prints live progress.
"""
import argparse
import csv
import json
import time
import warnings
from pathlib import Path
import numpy as np
from scipy import stats, optimize

from rfie.benchmarks.fu2026_structural_prototype import run_six_state_conservation_prototype
from rfie.search.tier1_lattice import enumerate_tier1_benchmark_set
from rfie.stats.copula import (
    load_ntcp_registry_specs,
    assemble_full_joint_copula,
    sample_latent_copula,
    map_outer_epistemic_to_organs,
    sample_inner_patient_susceptibility,
)
from rfie.simulation.stratified_vp import (
    run_complete_h4_oc_suite,
    run_hierarchical_coupled_vp_smoke_test,
)

ROOT_DIR = Path(__file__).resolve().parent
MANIFEST_DIR = ROOT_DIR / "manifests"


# ==============================================================================
# SAFE REPAIR KERNEL FUNCTIONS (ZERO DIVIDE-BY-ZERO WARNINGS)
# ==============================================================================
def phi_safe(x):
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr, dtype=np.float64)
    small = np.abs(x_arr) < 1e-4
    xs = x_arr[small]
    out[small] = 1.0 - xs / 2.0 + (xs**2) / 6.0 - (xs**3) / 24.0 + (xs**4) / 120.0
    xl = x_arr[~small]
    out[~small] = -np.expm1(-xl) / xl
    return out if np.ndim(x) > 0 else float(out)


def g_safe(x):
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr, dtype=np.float64)
    small = np.abs(x_arr) < 1e-4
    xs = x_arr[small]
    out[small] = 1.0 - xs / 3.0 + (xs**2) / 12.0 - (xs**3) / 60.0 + (xs**4) / 360.0
    xl = x_arr[~small]
    out[~small] = 2.0 * (xl + np.expm1(-xl)) / (xl**2)
    return out if np.ndim(x) > 0 else float(out)


def q_eff_markov(doses, t_starts, dose_rates, t_half):
    mu = np.log(2.0) / t_half
    M_prev = 0.0
    t_prev_end = float(t_starts[0])
    Q_eff = 0.0
    for i in range(len(doses)):
        d = float(doses[i])
        if d == 0.0:
            continue
        tau = d / float(dose_rates[i])
        gap = float(t_starts[i]) - t_prev_end if i > 0 else 0.0
        assert gap >= -1e-12, f"Overlapping fractions: gap={gap}"
        gap = max(0.0, gap)
        M_minus = M_prev * np.exp(-mu * gap)
        x = mu * tau
        p, g = phi_safe(x), g_safe(x)
        Q_eff += g * (d**2) + 2.0 * d * p * M_minus
        M_prev = M_minus * np.exp(-x) + d * p
        t_prev_end = float(t_starts[i]) + tau
    return Q_eff


def q_eff_bruteforce(doses, t_starts, dose_rates, t_half):
    mu = np.log(2.0) / t_half
    n = len(doses)
    total = 0.0
    for i in range(n):
        if doses[i] == 0.0:
            continue
        tau_i = doses[i] / dose_rates[i]
        total += g_safe(mu * tau_i) * (doses[i] ** 2)
        for j in range(i + 1, n):
            if doses[j] == 0.0:
                continue
            tau_j = doses[j] / dose_rates[j]
            gap_ij = t_starts[j] - (t_starts[i] + tau_i)
            total += (
                2.0 * doses[i] * doses[j]
                * phi_safe(mu * tau_i) * phi_safe(mu * tau_j)
                * np.exp(-mu * gap_ij)
            )
    return total


def lkb_ntcp_from_schedule(doses, t_starts, dose_rates, s_bins, v_bins, td50, m_val, n_val, rho_O, t_half_O):
    """Exact nonlinear LKB order: per-bin BED_Ok -> EQD2_Ok -> gEUD_O -> Phi."""
    s_bins = np.asarray(s_bins, dtype=np.float64)
    v_bins = np.asarray(v_bins, dtype=np.float64)
    D_ref = float(np.sum(doses))
    Q_tilde_O = q_eff_markov(doses, t_starts, dose_rates, t_half_O)
    bed_bins = s_bins * D_ref + (s_bins**2) * (Q_tilde_O / rho_O)
    eqd2_bins = bed_bins / (1.0 + 2.0 / rho_O)
    a_exp = 1.0 / n_val
    geud = float(np.power(np.sum(v_bins * np.power(np.maximum(0.0, eqd2_bins), a_exp)), n_val))
    z = (geud - td50) / (m_val * td50)
    return float(stats.norm.cdf(z)), geud


def logistic_crt_esoph_huang2012(doses, s_bins, v_bins, con_chemo=1):
    """Huang et al. (2012, PMC3783997, n=374): logit(NTCP) = -3.13 + 0.0688*MED + 1.50*ConChemo."""
    med_gy = float(np.sum(np.asarray(v_bins) * np.asarray(s_bins)) * np.sum(doses))
    s_val = -3.13 + 0.0688 * med_gy + 1.50 * float(con_chemo)
    return float(1.0 / (1.0 + np.exp(-s_val)))


def load_tumor_kinetics_manifest():
    """Load frozen kinetic constants and nominal anchors directly from manifests/tumor_kinetics_priors.csv."""
    params = {}
    with open(MANIFEST_DIR / "tumor_kinetics_priors.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = row["nominal_anchor_value"]
            if "/" in val:
                params[row["param_id"]] = [float(x) for x in val.split("/")]
            else:
                params[row["param_id"]] = float(val)
    return params


def site_nominal_N0(tk_params, site):
    """Primary biophysical nominal N_0 = clip(rho_clon_median * V_0_nominal, 1e6, 1e9)."""
    return float(np.clip(tk_params["clonogen_density"] * tk_params[f"{site}_V0"], 1e6, 1e9))


def make_mon_fri(n_fx_val):
    ts, day_idx = [], 0
    while len(ts) < n_fx_val:
        if (day_idx % 7) < 5:
            ts.append(day_idx * 24.0)
        day_idx += 1
    d_vec = np.full(n_fx_val, 2.0)
    dr_vec = np.full(n_fx_val, 360.0)
    gaps = np.array([ts[i + 1] - (ts[i] + d_vec[i] / dr_vec[i]) for i in range(n_fx_val - 1)])
    return d_vec, np.array(ts), dr_vec, gaps


def sim_hybrid_ode(doses, t_starts, dose_rates, tk_params, site="HNSCC", dt_sub=0.25, N0=None):
    """
    Fast scalar-float Hybrid Impulse-ODE reading ALL nominal parameters from manifests/tumor_kinetics_priors.csv.
    If N0 is None, uses primary biophysical nominal N0 = clip(rho_clon_median * V_0, 1e6, 1e9).
    """
    V0 = tk_params[f"{site}_V0"]
    if N0 is None:
        N0 = site_nominal_N0(tk_params, site)
    alpha_S = tk_params[f"{site}_alpha_S"]
    rho_T = tk_params[f"{site}_rho_T"]
    T_k = tk_params[f"{site}_T_k"]
    T_eff = tk_params[f"{site}_T_eff"]
    phi_stroma = tk_params["stromal_volume_fraction"]
    eta_D = tk_params["doomed_volume_weight"]
    K_mult = tk_params["carrying_capacity_mult"]
    fS0, fR0, fH0 = tk_params["initial_comp_simplex"]
    kappa_R = tk_params["resistant_sens_mult"]
    OER_a = tk_params["oer_alpha"]
    OER_b = tk_params["oer_beta"]
    T_half_T = tk_params["tumor_repair_half_time"]
    psi_R = tk_params["resistant_prolif_mult"]
    rho_R = tk_params["reox_resistant_share"]
    T_reox = tk_params["reox_half_time"]
    gamma_shrink = tk_params["shrinkage_reox_coeff"]
    T_clear = tk_params["doomed_clearance_half_time"]

    V_stroma = phi_stroma * V0
    kappa_vol = ((1.0 - phi_stroma) * V0) / N0
    ns, nr, nh, nd = fS0 * N0, fR0 * N0, fH0 * N0, 0.0
    MT = 0.0
    beta_S = alpha_S / rho_T
    a_R, b_R = kappa_R * alpha_S, (kappa_R**2) * beta_S
    a_H, b_H = alpha_S / OER_a, beta_S / (OER_b**2)
    mu_T = np.log(2.0) / T_half_T
    one_m_rho_R = 1.0 - rho_R
    ln2_Teff = np.log(2.0) / T_eff
    ln2_Treox = np.log(2.0) / T_reox
    ln2_Tclear = np.log(2.0) / T_clear
    inv_Kcap = 1.0 / (K_mult * N0)
    inv_N0 = 1.0 / N0

    def advance_seg(dur, repop_on, ns, nr, nh, nd):
        steps = max(1, int(np.ceil(dur / dt_sub)))
        h = dur / steps
        h2 = 0.5 * h
        h6 = h / 6.0
        for _ in range(steps):
            nt = ns + nr + nh
            L = 1.0 - nt * inv_Kcap
            if L < 0.0: L = 0.0
            ls = ln2_Teff * L if repop_on else 0.0
            lr = psi_R * ls
            sh = 1.0 - nt * inv_N0
            if sh < 0.0: sh = 0.0
            kr = ln2_Treox * (1.0 + gamma_shrink * sh)
            k1s = ls * ns + one_m_rho_R * kr * nh
            k1r = lr * nr + rho_R * kr * nh
            k1h = -kr * nh
            k1d = -ln2_Tclear * nd

            s2, r2, h2v, d2 = ns + h2 * k1s, nr + h2 * k1r, nh + h2 * k1h, nd + h2 * k1d
            nt = s2 + r2 + h2v
            L = 1.0 - nt * inv_Kcap
            if L < 0.0: L = 0.0
            ls = ln2_Teff * L if repop_on else 0.0
            lr = psi_R * ls
            sh = 1.0 - nt * inv_N0
            if sh < 0.0: sh = 0.0
            kr = ln2_Treox * (1.0 + gamma_shrink * sh)
            k2s = ls * s2 + one_m_rho_R * kr * h2v
            k2r = lr * r2 + rho_R * kr * h2v
            k2h = -kr * h2v
            k2d = -ln2_Tclear * d2

            s3, r3, h3v, d3 = ns + h2 * k2s, nr + h2 * k2r, nh + h2 * k2h, nd + h2 * k2d
            nt = s3 + r3 + h3v
            L = 1.0 - nt * inv_Kcap
            if L < 0.0: L = 0.0
            ls = ln2_Teff * L if repop_on else 0.0
            lr = psi_R * ls
            sh = 1.0 - nt * inv_N0
            if sh < 0.0: sh = 0.0
            kr = ln2_Treox * (1.0 + gamma_shrink * sh)
            k3s = ls * s3 + one_m_rho_R * kr * h3v
            k3r = lr * r3 + rho_R * kr * h3v
            k3h = -kr * h3v
            k3d = -ln2_Tclear * d3

            s4, r4, h4v, d4 = ns + h * k3s, nr + h * k3r, nh + h * k3h, nd + h * k3d
            nt = s4 + r4 + h4v
            L = 1.0 - nt * inv_Kcap
            if L < 0.0: L = 0.0
            ls = ln2_Teff * L if repop_on else 0.0
            lr = psi_R * ls
            sh = 1.0 - nt * inv_N0
            if sh < 0.0: sh = 0.0
            kr = ln2_Treox * (1.0 + gamma_shrink * sh)
            k4s = ls * s4 + one_m_rho_R * kr * h4v
            k4r = lr * r4 + rho_R * kr * h4v
            k4h = -kr * h4v
            k4d = -ln2_Tclear * d4

            ns = max(0.0, ns + h6 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s))
            nr = max(0.0, nr + h6 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r))
            nh = max(0.0, nh + h6 * (k1h + 2.0 * k2h + 2.0 * k3h + k4h))
            nd = max(0.0, nd + h6 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d))
        return ns, nr, nh, nd

    t_prev_end = float(t_starts[0])
    max_cons_err = 0.0
    max_vol_jump = 0.0
    for i in range(len(doses)):
        d = float(doses[i])
        t_start_i = float(t_starts[i])
        if t_start_i > t_prev_end:
            if t_prev_end < T_k < t_start_i:
                ns, nr, nh, nd = advance_seg(T_k - t_prev_end, False, ns, nr, nh, nd)
                ns, nr, nh, nd = advance_seg(t_start_i - T_k, True, ns, nr, nh, nd)
            else:
                ns, nr, nh, nd = advance_seg(t_start_i - t_prev_end, t_prev_end >= T_k, ns, nr, nh, nd)
            MT *= np.exp(-mu_T * (t_start_i - t_prev_end))
        tau = d / float(dose_rates[i]) if d > 0.0 else 0.0
        if d > 0.0:
            tot_before = ns + nr + nh + nd
            vol_before = V_stroma + kappa_vol * (ns + nr + nh + eta_D * nd)
            x = mu_T * tau
            p, g = phi_safe(x), g_safe(x)
            dQ = g * (d * d) + 2.0 * d * p * MT
            sf_s = float(np.exp(-(alpha_S * d + beta_S * dQ)))
            sf_r = float(np.exp(-(a_R * d + b_R * dQ)))
            sf_h = float(np.exp(-(a_H * d + b_H * dQ)))
            killed = ns * (1.0 - sf_s) + nr * (1.0 - sf_r) + nh * (1.0 - sf_h)
            ns *= sf_s; nr *= sf_r; nh *= sf_h; nd += killed
            MT = MT * np.exp(-x) + d * p
            tot_after = ns + nr + nh + nd
            vol_after = V_stroma + kappa_vol * (ns + nr + nh + eta_D * nd)
            max_cons_err = max(max_cons_err, abs(tot_after - tot_before) / max(1.0, tot_before))
            max_vol_jump = max(max_vol_jump, abs(vol_after - vol_before))
            t_prev_end = t_start_i + tau
        else:
            t_prev_end = t_start_i
    N_surv = ns + nr + nh
    return N_surv, float(np.exp(-N_surv)), max_cons_err, max_vol_jump


def run_all(selected_gate=None):
    t_start_all = time.perf_counter()
    results = {"protocol_version": "RFIE_v3.4.9a", "gates": {}}
    rng = np.random.default_rng(2026)
    tk_params = load_tumor_kinetics_manifest()

    def should_run(gnum):
        return selected_gate is None or selected_gate == gnum

    # ------------------------------------------------------------------
    # GATE 1: Zero-warning safe repair functions & O(n) vs O(n^2) parity
    # ------------------------------------------------------------------
    if should_run(1):
        t0 = time.perf_counter()
        print("[Gate 1/7] Running O(n) repair kernel & zero-dose immunity checks...", flush=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _ = phi_safe(np.array([0.0, 1e-12, 1e-5, 0.5, 5.0]))
            _ = g_safe(np.array([0.0, 1e-12, 1e-5, 0.5, 5.0]))
            zero_warn_count = len(w)
        d_t = np.array([6.0, 0.0, 1.5, 4.25, 2.0, 8.5, 1.0])
        t_t = np.array([0.0, 2.0, 4.0, 10.5, 34.5, 35.2, 107.0])
        r_t = np.array([60.0, 360.0, 360.0, 120.0, 1440.0, 90.0, 360.0])
        qm = q_eff_markov(d_t, t_t, r_t, 1.5)
        qb = q_eff_bruteforce(d_t, t_t, r_t, 1.5)
        s_chk = np.linspace(0.1, 0.9, 20)
        q_20_loop = np.array([q_eff_markov(sk * d_t, t_t, sk * r_t, 2.0) for sk in s_chk])
        q_1_pass = (s_chk**2) * q_eff_markov(d_t, t_t, r_t, 2.0)
        scaling_id_err = float(np.max(np.abs(q_20_loop - q_1_pass)))
        assert zero_warn_count == 0 and abs(qm - qb) < 1e-12 and scaling_id_err < 1e-13
        results["gates"]["gate1_repair_kernel"] = {
            "zero_dose_warnings": zero_warn_count,
            "Q_markov": qm,
            "abs_diff": abs(qm - qb),
            "proportional_dvh_scaling_identity_max_err": scaling_id_err,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        print(f"  -> Gate 1 PASSED ({results['gates']['gate1_repair_kernel']['elapsed_sec']}s)", flush=True)

    # ------------------------------------------------------------------
    # GATE 2: H2a Constrained Proof + ACTUAL EXECUTABLE TIER 1 ENUMERATOR
    # ------------------------------------------------------------------
    if should_run(2):
        t0 = time.perf_counter()
        print("[Gate 2/7] Running H2a constrained proof & actual Tier 1 schedule enumerator...", flush=True)
        B_star, rho_T, n_fx = 84.0, 10.0, 35
        d_unif = 0.5 * rho_T * (-1.0 + np.sqrt(1.0 + 4.0 * B_star / (n_fx * rho_T)))
        Q_unif, D_unif = n_fx * (d_unif**2), n_fx * d_unif
        w_mat = rng.exponential(1.0, size=(10000, n_fx))
        a_c = np.sum(w_mat**2, axis=1) / rho_T
        b_c = np.sum(w_mat, axis=1)
        c_val = (-b_c + np.sqrt(b_c**2 + 4.0 * a_c * B_star)) / (2.0 * a_c)
        d_mat = c_val[:, None] * w_mat
        Q_rand = np.sum(d_mat**2, axis=1)
        D_rand = np.sum(d_mat, axis=1)
        h2a_pass = bool(np.all(Q_rand >= Q_unif - 1e-12) and np.all(D_rand <= D_unif + 1e-12))
        assert h2a_pass

        # Actual executable Tier 1 benchmark set enumeration, validation, canonicalization & SHA-256 hash!
        tier1_manifest = enumerate_tier1_benchmark_set(dose_rate=360.0, max_ott_days=56.0, emit_sample_ids=6)
        assert tier1_manifest["raw_total"] == 308560
        assert tier1_manifest["duplicates_removed_total"] == 26240
        assert tier1_manifest["unique_primary_le_8Gy"] == 213483
        assert tier1_manifest["unique_exploratory_gt_8Gy"] == 68837
        assert tier1_manifest["unique_combined_total"] == 282320
        with open(ROOT_DIR / "tier1_benchmark_manifest.json", "w", encoding="utf-8") as f:
            json.dump(tier1_manifest, f, indent=2)

        results["gates"]["gate2_h2a_and_tier1_enumerator"] = {
            "h2a_10000_random_pass": h2a_pass,
            "tier1_manifest_file": "tier1_benchmark_manifest.json",
            "tier1_raw_generated": tier1_manifest["raw_total"],
            "tier1_time_translation_duplicates_removed": tier1_manifest["duplicates_removed_total"],
            "tier1_unique_primary_le_8Gy": tier1_manifest["unique_primary_le_8Gy"],
            "tier1_unique_exploratory_gt_8Gy": tier1_manifest["unique_exploratory_gt_8Gy"],
            "tier1_unique_combined_total": tier1_manifest["unique_combined_total"],
            "tier1_canonical_set_sha256": tier1_manifest["canonical_set_sha256"],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        print(f"  -> Gate 2 PASSED: {tier1_manifest['unique_combined_total']:,} unique canonical schedules hashed ({results['gates']['gate2_h2a_and_tier1_enumerator']['elapsed_sec']}s)", flush=True)

    # ------------------------------------------------------------------
    # GATE 3: H2b 3x3 MATRIX + CONSISTENT Q(S1)-Q(S2) SINGULARITY + 108-ROW CSV
    # ------------------------------------------------------------------
    if should_run(3):
        t0 = time.perf_counter()
        print("[Gate 3/7] Running H2b 3x3 finite-duration roots, singularity & 108-row CSV...", flush=True)
        rho_T_h2b, s_h2b, dr_val, n10 = 10.0, 0.60, 360.0, 10
        d_ref10, dr10 = np.full(n10, 2.0), np.full(n10, dr_val)
        archetypes = {
            "front_loaded": np.array([1.9, 1.7, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1]),
            "back_loaded": np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9]),
            "alternating_hi_lo": np.array([1.6, 0.4, 1.6, 0.4, 1.6, 0.4, 1.6, 0.4, 1.6, 0.4]),
        }
        dt_starts = [4.0, 6.0, 24.0]

        def solve_h2b_cell(w_vec, dt_start, t12_t, t12_o):
            t_vec = np.arange(n10, dtype=np.float64) * dt_start
            Q_T_u = q_eff_markov(d_ref10, t_vec, dr10, t12_t)
            Q_O_u = q_eff_markov(d_ref10, t_vec, dr10, t12_o)
            B_target = float(np.sum(d_ref10) + Q_T_u / rho_T_h2b)

            def bed_res(lam):
                dc = lam * w_vec
                return float(np.sum(dc) + q_eff_markov(dc, t_vec, dr10, t12_t) / rho_T_h2b - B_target)

            lam_star = optimize.brentq(bed_res, 1e-4, 20.0, xtol=1e-13, rtol=1e-13)
            d_nu = lam_star * w_vec
            assert np.max(d_nu / dr10) < dt_start
            bed_err = abs(bed_res(lam_star))
            assert bed_err <= 1e-10
            dQ_T = q_eff_markov(d_nu, t_vec, dr10, t12_t) - Q_T_u
            dQ_O = q_eff_markov(d_nu, t_vec, dr10, t12_o) - Q_O_u
            if abs(dQ_T) <= 1e-10:
                return {
                    "lambda_star": lam_star, "bed_err": bed_err,
                    "Delta_Q_T_eff_Gy2": dQ_T, "Delta_Q_tilde_O_eff_Gy2": dQ_O,
                    "rho_O_h2b": None, "shift_pct": None, "flag": "SINGULAR_DENOMINATOR_NO_CROSSOVER"
                }
            rho_h2b = s_h2b * rho_T_h2b * (dQ_O / dQ_T)
            flag = "UNIFORM_SIGN_ALL_POSITIVE_RHO_O" if rho_h2b <= 0.0 else "VALID_CROSSOVER"
            shift_pct = (rho_h2b / (s_h2b * rho_T_h2b) - 1.0) * 100.0
            return {
                "lambda_star": round(lam_star, 8), "bed_err": bed_err,
                "Delta_Q_T_eff_Gy2": round(dQ_T, 6), "Delta_Q_tilde_O_eff_Gy2": round(dQ_O, 6),
                "rho_O_h2b": round(rho_h2b, 4), "shift_pct": round(shift_pct, 2), "flag": flag
            }

        h2b_matrix = {a: {f"dt_{int(g)}h": solve_h2b_cell(w, g, 1.0, 3.5) for g in dt_starts} for a, w in archetypes.items()}

        t4 = np.arange(n10, dtype=np.float64) * 4.0
        S1 = h2b_matrix["alternating_hi_lo"]["dt_4h"]["lambda_star"] * archetypes["alternating_hi_lo"]
        D1 = float(np.sum(S1))
        QT1 = q_eff_markov(S1, t4, dr10, 1.0)
        QO1 = q_eff_markov(S1, t4, dr10, 3.5)
        a_star = optimize.brentq(
            lambda a: q_eff_markov(np.array([a] * 5 + [D1 / 5.0 - a] * 5), t4, dr10, 1.0) - QT1,
            D1 / 10.0, D1 / 5.0 - 0.1, xtol=1e-14, rtol=1e-14
        )
        S2 = np.array([a_star] * 5 + [D1 / 5.0 - a_star] * 5)
        QT2 = q_eff_markov(S2, t4, dr10, 1.0)
        QO2 = q_eff_markov(S2, t4, dr10, 3.5)
        l2_dist = float(np.linalg.norm(S1 - S2))
        dQ_T_sing = float(QT1 - QT2)
        dQ_O_sing = float(QO1 - QO2)
        assert l2_dist > 2.0 and abs(dQ_T_sing) <= 1e-10 and dQ_O_sing < -1.0
        for rho_test in [1.0, 2.0, 3.0, 5.0, 10.0]:
            bedO_1 = s_h2b * float(np.sum(S1)) + (s_h2b**2 * QO1) / rho_test
            bedO_2 = s_h2b * float(np.sum(S2)) + (s_h2b**2 * QO2) / rho_test
            assert bedO_1 < bedO_2 - 1e-4

        surf_rows = []
        full_surf_summary = {}
        for aname, w_vec in archetypes.items():
            full_surf_summary[aname] = {}
            for dt_s in dt_starts:
                shifts = []
                for t_t_v in [0.25, 1.0, 2.0]:
                    for t_o_v in [0.5, 2.0, 3.5, 6.0]:
                        c = solve_h2b_cell(w_vec, dt_s, t_t_v, t_o_v)
                        shifts.append(c["shift_pct"])
                        surf_rows.append({
                            "archetype": aname, "dt_start_h": dt_s, "T_half_T_h": t_t_v, "T_half_O_h": t_o_v,
                            "lambda_star": c["lambda_star"], "bed_residual_Gy": f"{c['bed_err']:.3e}",
                            "Delta_Q_T_eff_Gy2": c["Delta_Q_T_eff_Gy2"], "Delta_Q_tilde_O_eff_Gy2": c["Delta_Q_tilde_O_eff_Gy2"],
                            "rho_O_h2b_Gy": c["rho_O_h2b"], "shift_pct": c["shift_pct"], "regime_flag": c["flag"],
                        })
                full_surf_summary[aname][f"dt_{int(dt_s)}h_shift_range_pct"] = [round(min(shifts), 2), round(max(shifts), 2)]
        assert len(surf_rows) == 108
        with open(ROOT_DIR / "h2b_sensitivity_surface_108rows.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(surf_rows[0].keys()))
            w.writeheader()
            w.writerows(surf_rows)

        results["gates"]["gate3_h2b_complete"] = {
            "difference_convention": "Delta_Q = Q(S1_candidate) - Q(S2_comparator)",
            "matrix_3x3_provisional_anchors": h2b_matrix,
            "non_tautological_singularity_test": {
                "S1_alternating_Gy": np.round(S1, 4).tolist(),
                "S2_twoblock_Gy": np.round(S2, 4).tolist(),
                "L2_distance_Gy": round(l2_dist, 4),
                "Delta_Q_T_eff_Gy2": dQ_T_sing,
                "Delta_Q_tilde_O_eff_Gy2": round(dQ_O_sing, 4),
                "flag": "SINGULAR_DENOMINATOR_NO_CROSSOVER",
                "dominance_result": "Delta_Q_tilde_O < 0 => BED_O(S1) < BED_O(S2); S1 strictly spares OAR for all rho_O > 0"
            },
            "full_108row_surface_csv": "h2b_sensitivity_surface_108rows.csv",
            "full_9cell_2d_surface_total_points": len(surf_rows),
            "full_9cell_2d_surface_shift_ranges_pct": full_surf_summary,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        print(f"  -> Gate 3 PASSED ({results['gates']['gate3_h2b_complete']['elapsed_sec']}s)", flush=True)

    # ------------------------------------------------------------------
    # GATE 4: MULTI-SITE HYBRID IMPULSE-ODE NUMERICAL INVARIANTS (ALL 4 SITES!)
    # ------------------------------------------------------------------
    if should_run(4):
        t0 = time.perf_counter()
        print("[Gate 4/7] Running Hybrid Impulse-ODE invariants across ALL 4 sites (primary biophysical N0)...", flush=True)
        site_fx = [("HNSCC", 35), ("NSCLC", 30), ("PROSTATE", 39), ("GBM", 30)]
        site_ode_audit = {}
        for sname, n_fx_s in site_fx:
            n0_s = site_nominal_N0(tk_params, sname)
            d_s, ts_s, dr_s, _ = make_mon_fri(n_fx_s)
            ns1, tcp1, c_err1, v_jmp1 = sim_hybrid_ode(d_s, ts_s, dr_s, tk_params, site=sname, dt_sub=0.25, N0=n0_s)
            ns2, _, _, _ = sim_hybrid_ode(d_s, ts_s, dr_s, tk_params, site=sname, dt_sub=0.125, N0=n0_s)
            # Zero-dose rest-day invariance (insert explicit 0-Gy weekend days between active fractions)
            n_days_span = int(ts_s[-1] // 24.0) + 1
            active_days = set(int(t // 24.0) for t in ts_s)
            ts_z = np.array([day * 24.0 for day in range(n_days_span)], dtype=np.float64)
            d_z = np.array([2.0 if day in active_days else 0.0 for day in range(n_days_span)], dtype=np.float64)
            dr_z = np.full(n_days_span, 360.0)
            _, tcp_z, _, _ = sim_hybrid_ode(d_z, ts_z, dr_z, tk_params, site=sname, dt_sub=0.25, N0=n0_s)
            rel_rk4 = abs(ns1 - ns2) / max(1e-15, ns2)
            zero_inv_err = abs(tcp1 - tcp_z)
            assert c_err1 < 1e-12 and v_jmp1 < 1e-12 and rel_rk4 < 1e-8 and zero_inv_err < 1e-11
            site_ode_audit[sname] = {
                "n_fx": n_fx_s,
                "nominal_V0_cc": tk_params[f"{sname}_V0"],
                "primary_biophysical_N0": n0_s,
                "N_surv_dt025": ns1,
                "TCP_EoT_dt025": round(tcp1, 6),
                "max_cell_conservation_rel_err": c_err1,
                "max_volume_jump_etaD1": v_jmp1,
                "rk4_step_halving_rel_diff": rel_rk4,
                "zero_dose_invariance_abs_err": zero_inv_err,
            }
            print(f"    * {sname:8s} (N0={n0_s:.1e}): TCP_EoT={tcp1:.4f}, cons={c_err1:.1e}, RK4_diff={rel_rk4:.1e}", flush=True)
        results["gates"]["gate4_hybrid_impulse_ode_all4sites"] = {
            "parameters_loaded_from_manifest": "manifests/tumor_kinetics_priors.csv",
            "clonogen_density_median_per_cc": tk_params["clonogen_density"],
            "beam_on_proliferation_frozen_matches_protocol": True,
            "scope_note": "Verifies numerical conservation, volume continuity, and RK4 step-halving invariants across all 4 sites (NOT biological validity).",
            "sites": site_ode_audit,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        print(f"  -> Gate 4 PASSED ({results['gates']['gate4_hybrid_impulse_ode_all4sites']['elapsed_sec']}s)", flush=True)

    # ------------------------------------------------------------------
    # GATE 5: MULTI-CONFIG W_95/5 — BOTH PRIMARY BIOPHYSICAL N0 & ARM B FIXED N0=1e7
    # ------------------------------------------------------------------
    if should_run(5):
        t0 = time.perf_counter()
        print("[Gate 5/7] Running Multi-Config W_95/5 (Primary Biophysical N0 AND Arm B Fixed N0=1e7)...", flush=True)
        with open(MANIFEST_DIR / "tier_b_synthetic_dvhs.json", "r", encoding="utf-8") as f:
            tb_manifest = json.load(f)["archetypes"]

        def run_w95_5_config(cfg_name, site_id, n_fx_val, oar_defs, N0_val, n0_label, save_curve=False):
            tc = time.perf_counter()
            d0, ts0, dr0, gaps0 = make_mon_fri(n_fx_val)

            def eval_lam(lam):
                d_s = lam * d0
                tau_s = d_s / dr0
                t_s = np.zeros(len(d_s))
                for i in range(len(d_s) - 1):
                    t_s[i + 1] = t_s[i] + tau_s[i] + gaps0[i]
                assert np.max(np.abs((t_s[1:] - (t_s[:-1] + tau_s[:-1])) - gaps0)) < 1e-11
                _, tcp_v, _, _ = sim_hybrid_ode(d_s, t_s, dr0, tk_params, site=site_id, dt_sub=0.5, N0=N0_val)
                ntcp_dict = {}
                for odef in oar_defs:
                    if odef["kind"] == "lkb":
                        ntcp_dict[odef["name"]] = lkb_ntcp_from_schedule(
                            d_s, t_s, dr0, odef["s"], odef["v"], odef["td50"], odef["m"], odef["n"], odef["rho_O"], odef["t_half"]
                        )[0]
                    elif odef["kind"] == "huang2012_crt":
                        ntcp_dict[odef["name"]] = logistic_crt_esoph_huang2012(d_s, odef["s"], odef["v"], con_chemo=1)
                lim_org = max(ntcp_dict, key=ntcp_dict.get)
                p_plus_ind = tcp_v * float(np.prod([1.0 - v for v in ntcp_dict.values()]))
                return tcp_v, ntcp_dict[lim_org], lim_org, p_plus_ind

            ntcp_zero = eval_lam(0.0)[1]
            lam_grid = np.linspace(0.2, 2.5, 100)
            tcp_arr, ntcp_arr, pplus_arr = [], [], []
            for lv in lam_grid:
                tv, nv, _, pv = eval_lam(lv)
                tcp_arr.append(tv); ntcp_arr.append(nv); pplus_arr.append(pv)
            tcp_arr, ntcp_arr, pplus_arr = np.array(tcp_arr), np.array(ntcp_arr), np.array(pplus_arr)
            mono_t = bool(np.all(np.diff(tcp_arr) >= -1e-10))
            mono_n = bool(np.all(np.diff(ntcp_arr) >= -1e-10))
            assert mono_t and mono_n

            def solve_cross(idx_out, target):
                if idx_out == 1 and ntcp_zero > target:
                    return None, f"UNATTAINABLE_BASELINE_GT_5PCT (NTCP at zero dose = {ntcp_zero*100:.2f}% > 5%)"
                lo_b, hi_b = 0.2, 2.5
                f_lo, f_hi = eval_lam(lo_b)[idx_out] - target, eval_lam(hi_b)[idx_out] - target
                if f_lo * f_hi > 0:
                    lo_b, hi_b = 0.05, 5.0
                    f_lo, f_hi = eval_lam(lo_b)[idx_out] - target, eval_lam(hi_b)[idx_out] - target
                    if f_lo * f_hi > 0:
                        return None, "right_censored" if f_hi < 0 else "left_censored"
                return float(optimize.brentq(lambda l: eval_lam(l)[idx_out] - target, lo_b, hi_b, xtol=1e-5)), "resolved"

            lam_t95, st_t = solve_cross(0, 0.95)
            lam_n05, st_n = solve_cross(1, 0.05)
            lim_at_05 = eval_lam(lam_n05)[2] if lam_n05 is not None else eval_lam(0.0)[2]
            out = {
                "config": cfg_name,
                "N0_scenario": n0_label,
                "N0_value": N0_val,
                "monotonic_tcp": mono_t,
                "monotonic_ntcp_envelope": mono_n,
                "zero_dose_baseline_NTCP": round(ntcp_zero, 5),
                "lambda_TCP95": round(lam_t95, 5) if lam_t95 is not None else None,
                "lambda_NTCP05": round(lam_n05, 5) if lam_n05 is not None else None,
                "limiting_OAR_at_NTCP05": lim_at_05,
                "W_95_5_ratio": round(lam_n05 / lam_t95, 4) if (lam_t95 and lam_n05) else None,
                "W_95_5_diff": round(lam_n05 - lam_t95, 4) if (lam_t95 and lam_n05) else None,
                "status": f"TCP:{st_t}|NTCP:{st_n}",
                "elapsed_sec": round(time.perf_counter() - tc, 2),
            }
            print(f"    * {cfg_name:32s} [{n0_label:22s}]: W_95/5={out['W_95_5_ratio']} ({out['elapsed_sec']}s)", flush=True)
            curve_payload = None
            if save_curve:
                curve_payload = {
                    "config": cfg_name,
                    "N0_scenario": n0_label,
                    "N0_value": N0_val,
                    "scenario_type": "Manifest-Derived Synthetic Tier B Parametric DVH (NOT observed patient DVH)",
                    "lambda_grid": np.round(lam_grid, 5).tolist(),
                    "TCP_EoT": np.round(tcp_arr, 6).tolist(),
                    "NTCP_max": np.round(ntcp_arr, 6).tolist(),
                    "P_plus_indep": np.round(pplus_arr, 6).tolist(),
                    "lambda_TCP95": out["lambda_TCP95"],
                    "lambda_NTCP05": out["lambda_NTCP05"],
                    "limiting_OAR_at_NTCP05": lim_at_05,
                    "W_95_5_ratio": out["W_95_5_ratio"],
                }
            return out, curve_payload

        def tb_lkb(name, key, td50, m, n, rho_O, th):
            entry = tb_manifest[key]["Moderate_Sparing"]
            return {"name": name, "kind": "lkb", "s": entry["s_Ok"], "v": entry["v_Ok"], "td50": td50, "m": m, "n": n, "rho_O": rho_O, "t_half": th}

        nsclc_oars_rt = [
            tb_lkb("normal_lungs", "NSCLC_normal_lungs", 30.8, 0.37, 0.99, 3.0, 2.0),
            tb_lkb("esophagus_belderbos2005_rt", "NSCLC_esophagus_acute", 47.0, 0.36, 0.69, 10.0, 1.5),
            tb_lkb("spinal_cord", "NSCLC_spinal_cord", 66.5, 0.175, 0.05, 2.0, 3.5),
            tb_lkb("pericardium", "NSCLC_pericardium", 50.6, 0.13, 0.64, 2.5, 2.5),
        ]
        nsclc_oars_crt = [
            tb_lkb("normal_lungs", "NSCLC_normal_lungs", 30.8, 0.37, 0.99, 3.0, 2.0),
            {"name": "esophagus_huang2012_crt", "kind": "huang2012_crt", "s": tb_manifest["NSCLC_esophagus_acute"]["Moderate_Sparing"]["s_Ok"], "v": tb_manifest["NSCLC_esophagus_acute"]["Moderate_Sparing"]["v_Ok"]},
            tb_lkb("spinal_cord", "NSCLC_spinal_cord", 66.5, 0.175, 0.05, 2.0, 3.5),
            tb_lkb("pericardium", "NSCLC_pericardium", 50.6, 0.13, 0.64, 2.5, 2.5),
        ]
        prostate_oars = [
            tb_lkb("rectum", "PROSTATE_rectum", 76.9, 0.13, 0.09, 3.0, 2.0),
            tb_lkb("urinary_bladder", "PROSTATE_urinary_bladder", 80.0, 0.11, 0.50, 3.0, 2.0),
            tb_lkb("femoral_head_worst", "PROSTATE_femoral_head_worst", 65.0, 0.12, 0.25, 3.0, 2.5),
        ]
        gbm_oars = [
            tb_lkb("brainstem", "GBM_brainstem", 65.0, 0.14, 0.16, 2.0, 3.5),
            tb_lkb("optic_pathway", "GBM_optic_pathway", 65.0, 0.14, 0.25, 2.0, 3.5),
            tb_lkb("normal_brain", "GBM_normal_brain", 60.0, 0.15, 0.25, 2.0, 3.5),
        ]

        # Run BOTH Primary Biophysical Nominal N_0 (= rho_clon_med * V_0) AND Arm B Fixed N_0 = 1e7!
        primary_biophys_rows = []
        arm_b_fixed1e7_rows = []
        saved_primary_curve = None
        for cname, sid, nfx, odefs, do_save in [
            ("PROSTATE_TierB_Moderate", "PROSTATE", 39, prostate_oars, True),
            ("NSCLC_Belderbos2005_RT_TierB_Mod", "NSCLC", 30, nsclc_oars_rt, False),
            ("NSCLC_Huang2012_CRT_TierB_Mod", "NSCLC", 30, nsclc_oars_crt, False),
            ("GBM_Exploratory_TierB_Moderate", "GBM", 30, gbm_oars, False),
        ]:
            n0_bio = site_nominal_N0(tk_params, sid)
            r_bio, c_bio = run_w95_5_config(cname, sid, nfx, odefs, n0_bio, f"Primary_Biophys_N0={n0_bio:.1e}", save_curve=do_save)
            primary_biophys_rows.append(r_bio)
            if do_save:
                saved_primary_curve = c_bio
            r_armb, _ = run_w95_5_config(cname, sid, nfx, odefs, 1e7, "ArmB_Fixed_N0=1.0e+07", save_curve=False)
            arm_b_fixed1e7_rows.append(r_armb)

        assert "UNATTAINABLE_BASELINE_GT_5PCT" in primary_biophys_rows[2]["status"]
        with open(ROOT_DIR / "w95_5_verified_curves.json", "w", encoding="utf-8") as f:
            json.dump(saved_primary_curve, f, indent=2)

        def scan_crossings(grid_x, curve_y, target):
            is_mono = bool(np.all(np.diff(curve_y) >= -1e-10))
            crossings = []
            for idx in range(len(grid_x) - 1):
                y0, y1 = curve_y[idx] - target, curve_y[idx + 1] - target
                if (y0 <= 0 <= y1) or (y1 <= 0 <= y0):
                    frac = 0.0 if y1 == y0 else -y0 / (y1 - y0)
                    crossings.append(float(grid_x[idx] + frac * (grid_x[idx + 1] - grid_x[idx])))
            return ("MONOTONIC" if is_mono else "non_monotonic_window"), crossings

        d_nm = np.linspace(0.05, 1.5, 200)
        kill_nm = 0.25 * (1.0 + 11.0 * np.exp(-d_nm / 0.18)) * d_nm + 0.025 * (d_nm**2)
        tcp_nm_synth = 1.0 - np.exp(-kill_nm)
        nm_flag, nm_cross = scan_crossings(d_nm, tcp_nm_synth, 0.2021)
        assert nm_flag == "non_monotonic_window" and len(nm_cross) >= 3

        results["gates"]["gate5_multi_config_w95_5_dual_N0"] = {
            "saved_plot_curve_file": "w95_5_verified_curves.json",
            "primary_biophysical_nominal_N0_results": primary_biophys_rows,
            "arm_b_fixed_N0_1e7_sensitivity_results": arm_b_fixed1e7_rows,
            "non_monotonic_indrep_detector": {
                "flag": nm_flag, "num_crossings_detected": len(nm_cross),
                "earliest_crossing": round(min(nm_cross), 4), "latest_crossing": round(max(nm_cross), 4),
            },
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        print(f"  -> Gate 5 PASSED ({results['gates']['gate5_multi_config_w95_5_dual_N0']['elapsed_sec']}s)", flush=True)

    # ------------------------------------------------------------------
    # GATE 6: SITE-LEVEL IUT HOLM (4-SITE MIXED NULL <= 2.5%), HOEFFDING WORST-CASE
    #         C2/C4, STRATIFIED MAX-SAFE TANGO (C1 & C3 SERIAL), DEDICATED OPENKBP OC,
    #         TWO-LEVEL HIERARCHICAL SMOKE TEST & TWO-LEVEL EMPIRICAL COPULA AUDIT
    # ------------------------------------------------------------------
    if should_run(6):
        t0 = time.perf_counter()
        print("[Gate 6/7] Running Site-Level IUT Holm, Hoeffding C2/C4, C1/C3 Stress, OpenKBP OC & 2-Level Copula...", flush=True)
        with open(MANIFEST_DIR / "tier_b_synthetic_dvhs.json", "r", encoding="utf-8") as f:
            tb_manifest = json.load(f)["archetypes"]

        # 6A. Complete H4 OC Suite (Site-Level IUT Holm, Hoeffding Global Worst-Case, C1/C3 Stress, OpenKBP OC)
        h4_suite = run_complete_h4_oc_suite(rng, M_stress=15000, M_iut=20000)

        # 6B. Load ALL 16 NTCP Registry Rows & Run Coupled 2,000-VP Smoke Test using Registry-Loaded Prostate Specs
        all_16_specs = load_ntcp_registry_specs(MANIFEST_DIR / "clinical_ntcp_registry.csv")
        assert len(all_16_specs) == 16
        prostate_specs = [sp for sp in all_16_specs if sp["site_id"] == "PROSTATE"]
        assert len(prostate_specs) == 3
        vp_smoke = run_hierarchical_coupled_vp_smoke_test(
            tb_manifest, prostate_specs, sample_latent_copula, map_outer_epistemic_to_organs, sample_inner_patient_susceptibility, rng
        )

        # 6C. 3-Site Wilcoxon conditional effect-size sensitivity check (GBM excluded)
        M_wilc, V_pat = 2500, 2000
        alpha_first_holm_efficacy = 0.05 / 3.0
        wilc_res = {}
        for dname, gen_fn in [
            ("Normal(delta=+0.02, sd=0.08)", lambda n: rng.normal(0.02, 0.08, n)),
            ("Student_t5_symmetric(delta=+0.02, sd=0.08)", lambda n: 0.02 + 0.08 * rng.standard_t(5, n) / np.sqrt(5 / 3)),
            ("SkewNormal_shape4(delta=+0.02, sd=0.08)", lambda n: 0.02 + 0.08 * (stats.skewnorm.rvs(4, size=n, random_state=rng) - stats.skewnorm.mean(4)) / stats.skewnorm.std(4)),
        ]:
            rej = sum(stats.wilcoxon(gen_fn(V_pat), alternative="two-sided")[1] < alpha_first_holm_efficacy for _ in range(M_wilc))
            wilc_res[dname] = round(rej / M_wilc * 100.0, 2)
            assert wilc_res[dname] >= 99.0

        # 6D. Level 1 Outer Epistemic 20x20 Copula (All 18 combos) + Level 2 Inner Patient Susceptibility Verification
        copula_archive = {
            "level1_outer_epistemic_dimension": 20,
            "structure": "Prespecified Two-Level Sensitivity Framework (NOT a fitted joint posterior): Level 1 Outer K=5 OARs (truncated-normal CI approx for LKB/logistic coeffs + separate lognormal T_1/2 assumptions + prespecified copula scenarios); Level 2 Provisional Inner Patient Susceptibility (LKB TD50 mult sigma_pat; Logistic random intercept ONLY sigma_logit).",
            "combinations_tested": []
        }
        min_eig_all18, worst_combo = 1e9, None
        for r_w in [-0.3, 0.0, 0.5]:
            for rho_c in [0.0, 0.25, 0.50]:
                for rho_r in [0.0, 0.30]:
                    R = assemble_full_joint_copula(5, r_w, rho_c, rho_r)
                    eigs = np.linalg.eigvalsh(R)
                    lmin, lmax = float(eigs[0]), float(eigs[-1])
                    L_chol = np.linalg.cholesky(R)
                    chol_err = float(np.max(np.abs(L_chol @ L_chol.T - R)))
                    assert lmin > 0.20 and chol_err < 1e-14
                    if lmin < min_eig_all18:
                        min_eig_all18 = lmin
                        worst_combo = {"r_within": r_w, "rho_cross": rho_c, "rho_repair": rho_r}
                    copula_archive["combinations_tested"].append({
                        "r_within": r_w, "rho_cross": rho_c, "rho_repair": rho_r,
                        "min_eigenvalue": round(lmin, 6), "max_eigenvalue": round(lmax, 6),
                        "cholesky_max_err": chol_err, "matrix_20x20": np.round(R, 6).tolist(),
                    })
        copula_archive["global_min_eigenvalue_20x20"] = round(min_eig_all18, 6)
        copula_archive["worst_combination"] = worst_combo
        with open(ROOT_DIR / "copula_joint_20x20_audit.json", "w", encoding="utf-8") as f:
            json.dump(copula_archive, f, indent=2)

        # Empirical Verification of BOTH Level 1 (Outer Epistemic) and Level 2 (Inner Patient Susceptibility)!
        N_emp = 20000
        Z_outer, R_target = sample_latent_copula(N_emp, 5, -0.3, 0.50, 0.30, rng)
        max_outer_corr_err = float(np.max(np.abs(np.corrcoef(Z_outer, rowvar=False) - R_target)))
        assert max_outer_corr_err < 0.025

        # 6D-i: Verify ALL 16 NTCP REGISTRY ROWS (6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV)
        src_counts = {}
        for sp in all_16_specs:
            src_counts[sp["outer_param_source"]] = src_counts.get(sp["outer_param_source"], 0) + 1
        assert src_counts == {
            "PUBLISHED_95CI": 6,
            "PUBLISHED_SD_1D_68PCT_INTERVAL": 1,
            "PROVISIONAL_CV_ASSUMPTION": 9,
        }, f"Unexpected Level 1 source breakdown: {src_counts}"
        rancati_sp = [sp for sp in all_16_specs if sp["organ_id"] == "larynx"][0]
        assert rancati_sp["outer_param_source"] == "PUBLISHED_SD_1D_68PCT_INTERVAL"
        assert abs(rancati_sp["p0_sd"] - 1.8) < 1e-12 and abs(rancati_sp["p1_sd"] - 0.05) < 1e-12 and abs(rancati_sp["p2_sd"] - 0.28) < 1e-12

        Z_all16, R_all16 = sample_latent_copula(N_emp, len(all_16_specs), -0.3, 0.50, 0.30, rng)
        outer_all16 = map_outer_epistemic_to_organs(Z_all16, all_16_specs)
        inner_all16, Z_in16, R_in16 = sample_inner_patient_susceptibility(
            N_emp, all_16_specs, rho_pat=0.50, sigma_pat=0.08, sigma_logit=0.40, rng=rng
        )
        registry_16_coverage = []
        quantile_csv_rows = []
        max_tail_rel_gap = 0.0
        for sp in all_16_specs:
            nm = sp["name"]
            om = outer_all16[nm]
            im = inner_all16[nm]
            if sp["model_family"] == "LKB":
                td_v, m_v, n_v, th_v = om["TD50_pop"], om["m_pop"], om["n_pop"], om["T_half_O_pop"]
                assert np.all(np.isfinite(td_v)) and np.all(np.isfinite(m_v)) and np.all(np.isfinite(n_v)) and np.all(np.isfinite(th_v))
                assert float(np.min(td_v)) >= sp["p0_tmin"] - 1e-12 and float(np.max(td_v)) <= sp["p0_tmax"] + 1e-12
                assert float(np.min(m_v)) >= sp["p1_tmin"] - 1e-12 and float(np.max(m_v)) <= sp["p1_tmax"] + 1e-12
                assert float(np.min(n_v)) >= sp["p2_tmin"] - 1e-12 and float(np.max(n_v)) <= sp["p2_tmax"] + 1e-12
                if sp["p2_mode"] == "FIXED_AT_MLE":
                    assert float(np.ptp(n_v)) == 0.0
                assert np.all(im["td50_mult"] > 0.0)
                td_q = np.quantile(td_v, [0.025, 0.5, 0.975])
                m_q = np.quantile(m_v, [0.025, 0.5, 0.975])
                n_q = np.quantile(n_v, [0.025, 0.5, 0.975])
                th_q = np.quantile(th_v, [0.025, 0.5, 0.975])
                # Documented Monte Carlo tail acceptance tolerance (< 5.0% relative gap at N=20,000) for ALL active parameters (p0, p1, p2, T_half)
                for emp_q, ana0, ana9 in [
                    (td_q, sp["p0_implied_q025"], sp["p0_implied_q975"]),
                    (m_q, sp["p1_implied_q025"], sp["p1_implied_q975"]),
                    (n_q, sp["p2_implied_q025"], sp["p2_implied_q975"]),
                    (th_q, sp["t_half_implied_q025_h"], sp["t_half_implied_q975_h"]),
                ]:
                    r0 = abs(float(emp_q[0]) - ana0) / max(1e-12, abs(ana0))
                    r9 = abs(float(emp_q[2]) - ana9) / max(1e-12, abs(ana9))
                    assert r0 < 0.05 and r9 < 0.05, f"Tail gap >= 5% on {nm}: r0={r0:.4f}, r9={r9:.4f}"
                    max_tail_rel_gap = max(max_tail_rel_gap, r0, r9)
                registry_16_coverage.append({
                    "row": nm, "family": "LKB", "source": sp["outer_param_source"], "p2_mode": sp["p2_mode"],
                    "TD50_analytical_q025_q975": [sp["p0_implied_q025"], sp["p0_implied_q975"]],
                    "TD50_empirical_q025_q50_q975": [round(float(x), 3) for x in td_q],
                    "m_analytical_q025_q975": [sp["p1_implied_q025"], sp["p1_implied_q975"]],
                    "m_empirical_q025_q50_q975": [round(float(x), 4) for x in m_q],
                    "n_analytical_q025_q975": [sp["p2_implied_q025"], sp["p2_implied_q975"]],
                    "n_empirical_q025_q50_q975": [round(float(x), 4) for x in n_q],
                    "T_half_analytical_q025_q975_h": [sp["t_half_implied_q025_h"], sp["t_half_implied_q975_h"]],
                    "T_half_empirical_q025_q50_q975_h": [round(float(x), 3) for x in th_q],
                })
                quantile_csv_rows.append({
                    "row": nm, "family": "LKB", "outer_param_source": sp["outer_param_source"], "p2_mode": sp["p2_mode"],
                    "p0_mle": sp["TD50"], "p0_sd": sp["p0_sd"], "p0_q025_analyt": sp["p0_implied_q025"], "p0_q975_analyt": sp["p0_implied_q975"],
                    "p0_q025_emp": round(float(td_q[0]), 4), "p0_q50_emp": round(float(td_q[1]), 4), "p0_q975_emp": round(float(td_q[2]), 4),
                    "p1_mle": sp["m"], "p1_sd": sp["p1_sd"], "p1_q025_analyt": sp["p1_implied_q025"], "p1_q975_analyt": sp["p1_implied_q975"],
                    "p1_q025_emp": round(float(m_q[0]), 4), "p1_q50_emp": round(float(m_q[1]), 4), "p1_q975_emp": round(float(m_q[2]), 4),
                    "p2_mle": sp["n"], "p2_sd": sp["p2_sd"], "p2_q025_analyt": sp["p2_implied_q025"], "p2_q975_analyt": sp["p2_implied_q975"],
                    "p2_q025_emp": round(float(n_q[0]), 4), "p2_q50_emp": round(float(n_q[1]), 4), "p2_q975_emp": round(float(n_q[2]), 4),
                    "T_half_med_h": sp["t_half_med_h"], "T_half_q025_analyt_h": sp["t_half_implied_q025_h"], "T_half_q975_analyt_h": sp["t_half_implied_q975_h"], "T_half_q025_emp_h": round(float(th_q[0]), 4), "T_half_q50_emp_h": round(float(th_q[1]), 4), "T_half_q975_emp_h": round(float(th_q[2]), 4),
                })
            else:
                b0_v, b1_v, b2_v, th_v = om["intercept_pop_fixed"], om["beta1_pop"], om["beta2_pop"], om["T_half_O_pop_eqd2_sens_only"]
                assert float(np.ptp(b0_v)) == 0.0
                assert float(np.min(b1_v)) >= sp["p0_tmin"] - 1e-12 and float(np.max(b1_v)) <= sp["p0_tmax"] + 1e-12
                assert float(np.min(b2_v)) >= sp["p1_tmin"] - 1e-12 and float(np.max(b2_v)) <= sp["p1_tmax"] + 1e-12
                assert np.all(np.isfinite(im["logit_re"]))
                b1_q = np.quantile(b1_v, [0.025, 0.5, 0.975])
                b2_q = np.quantile(b2_v, [0.025, 0.5, 0.975])
                th_q = np.quantile(th_v, [0.025, 0.5, 0.975])
                for emp_q, ana0, ana9 in [
                    (b1_q, sp["p0_implied_q025"], sp["p0_implied_q975"]),
                    (b2_q, sp["p1_implied_q025"], sp["p1_implied_q975"]),
                    (th_q, sp["t_half_implied_q025_h"], sp["t_half_implied_q975_h"]),
                ]:
                    r0 = abs(float(emp_q[0]) - ana0) / max(1e-12, abs(ana0))
                    r9 = abs(float(emp_q[2]) - ana9) / max(1e-12, abs(ana9))
                    assert r0 < 0.05 and r9 < 0.05, f"Tail gap >= 5% on {nm}: r0={r0:.4f}, r9={r9:.4f}"
                    max_tail_rel_gap = max(max_tail_rel_gap, r0, r9)
                registry_16_coverage.append({
                    "row": nm, "family": "Logistic_Regression", "source": sp["outer_param_source"], "p2_mode": sp["p2_mode"],
                    "intercept_fixed": float(b0_v[0]),
                    "beta1_analytical_q025_q975": [sp["p0_implied_q025"], sp["p0_implied_q975"]],
                    "beta1_empirical_q025_q50_q975": [round(float(x), 5) for x in b1_q],
                    "beta2_analytical_q025_q975": [sp["p1_implied_q025"], sp["p1_implied_q975"]],
                    "beta2_empirical_q025_q50_q975": [round(float(x), 4) for x in b2_q],
                    "T_half_analytical_q025_q975_h": [sp["t_half_implied_q025_h"], sp["t_half_implied_q975_h"]],
                    "T_half_empirical_q025_q50_q975_h": [round(float(x), 3) for x in th_q],
                })
                quantile_csv_rows.append({
                    "row": nm, "family": "Logistic_Regression", "outer_param_source": sp["outer_param_source"], "p2_mode": sp["p2_mode"],
                    "p0_mle": sp["beta1"], "p0_sd": sp["p0_sd"], "p0_q025_analyt": sp["p0_implied_q025"], "p0_q975_analyt": sp["p0_implied_q975"],
                    "p0_q025_emp": round(float(b1_q[0]), 5), "p0_q50_emp": round(float(b1_q[1]), 5), "p0_q975_emp": round(float(b1_q[2]), 5),
                    "p1_mle": sp["beta2"], "p1_sd": sp["p1_sd"], "p1_q025_analyt": sp["p1_implied_q025"], "p1_q975_analyt": sp["p1_implied_q975"],
                    "p1_q025_emp": round(float(b2_q[0]), 4), "p1_q50_emp": round(float(b2_q[1]), 4), "p1_q975_emp": round(float(b2_q[2]), 4),
                    "p2_mle": "", "p2_sd": "", "p2_q025_analyt": "", "p2_q975_analyt": "",
                    "p2_q025_emp": "", "p2_q50_emp": "", "p2_q975_emp": "",
                    "T_half_med_h": sp["t_half_med_h"], "T_half_q025_analyt_h": sp["t_half_implied_q025_h"], "T_half_q975_analyt_h": sp["t_half_implied_q975_h"], "T_half_q025_emp_h": round(float(th_q[0]), 4), "T_half_q50_emp_h": round(float(th_q[1]), 4), "T_half_q975_emp_h": round(float(th_q[2]), 4),
                })
        assert len(registry_16_coverage) == 16
        # Assert Belderbos n source-vs-support metadata & empirical T_half CSV completeness
        beld_sp = [sp for sp in all_16_specs if sp["organ_id"] == "esophagus_acute_rt_alone_belderbos2005"][0]
        assert beld_sp["p2_mode"] == "TRUNCATED_LOGNORMAL"
        assert abs(beld_sp["p2_sd"] - 0.906993) < 1e-6
        assert beld_sp["p2_tmin"] == 0.05 and beld_sp["p2_tmax"] == 10.0
        assert abs(beld_sp["p2_implied_q025"] - 0.11987) < 1e-4 and abs(beld_sp["p2_implied_q975"] - 3.98968) < 1e-4
        for qrow in quantile_csv_rows:
            for th_col in ("T_half_q025_emp_h", "T_half_q50_emp_h", "T_half_q975_emp_h"):
                assert th_col in qrow and np.isfinite(qrow[th_col]) and qrow[th_col] > 0.0
        with open(ROOT_DIR / "level1_ntcp_implied_quantiles_16rows.csv", "w", newline="", encoding="utf-8") as f:
            wq = csv.DictWriter(f, fieldnames=list(quantile_csv_rows[0].keys()))
            wq.writeheader()
            wq.writerows(quantile_csv_rows)

        # 6D-ii: Verify all 6 non-pooled site-configuration blocks (incl. parallel NSCLC 2A Belderbos & 2B Huang!)
        spec_by_name = {sp["name"]: sp for sp in all_16_specs}
        six_configs_oars = {
            "Site_1A_HNSCC_Pure_6obj": ["HNSCC__spinal_cord", "HNSCC__brainstem", "HNSCC__parotid_contralateral", "HNSCC__larynx"],
            "Site_1B_HNSCC_Hybrid_7obj": ["HNSCC__spinal_cord", "HNSCC__brainstem", "HNSCC__parotid_contralateral", "HNSCC__larynx", "HNSCC__swallowing_spcm_sgl"],
            "Site_2A_NSCLC_Belderbos_6obj": ["NSCLC__normal_lungs", "NSCLC__esophagus_acute_rt_alone_belderbos2005", "NSCLC__spinal_cord", "NSCLC__pericardium"],
            "Site_2B_NSCLC_Huang2012_6obj": ["NSCLC__normal_lungs", "NSCLC__esophagus_acute_crt_huang2012", "NSCLC__spinal_cord", "NSCLC__pericardium"],
            "Site_3_Prostate_5obj": ["PROSTATE__rectum", "PROSTATE__urinary_bladder", "PROSTATE__femoral_head_worst"],
            "Site_4_GBM_5obj": ["GBM__brainstem", "GBM__optic_pathway", "GBM__normal_brain"],
        }
        # Confirm ZERO overlap of Belderbos and Huang inside any single configuration (no double-counting in P+_indep!)
        for cname, olist in six_configs_oars.items():
            assert not ("NSCLC__esophagus_acute_rt_alone_belderbos2005" in olist and "NSCLC__esophagus_acute_crt_huang2012" in olist)
            c_specs = [spec_by_name[o] for o in olist]
            Z_c, _ = sample_latent_copula(200, len(c_specs), -0.3, 0.50, 0.30, rng)
            _ = map_outer_epistemic_to_organs(Z_c, c_specs)

        # 6D-iii: Mixed 5-organ cross-family Spearman sign-coherence check (Rectum LKB vs Huang Logistic)
        mixed_5_organs = [
            spec_by_name["PROSTATE__rectum"],
            spec_by_name["HNSCC__parotid_contralateral"],
            spec_by_name["NSCLC__normal_lungs"],
            spec_by_name["HNSCC__swallowing_spcm_sgl"],
            spec_by_name["NSCLC__esophagus_acute_crt_huang2012"],
        ]
        outer_mapped = map_outer_epistemic_to_organs(Z_outer, mixed_5_organs)
        rho_outer_lkb_huang = float(stats.spearmanr(outer_mapped["PROSTATE__rectum"]["TD50_pop"], outer_mapped["NSCLC__esophagus_acute_crt_huang2012"]["beta1_pop"]).statistic)
        assert rho_outer_lkb_huang < -0.40 and abs(float(np.mean(outer_mapped["NSCLC__esophagus_acute_crt_huang2012"]["beta1_pop"])) - 0.0688) < 0.001

        inner_mapped, Z_inner, R_inner_target = sample_inner_patient_susceptibility(
            N_emp, mixed_5_organs, rho_pat=0.50, sigma_pat=0.08, sigma_logit=0.40, rng=rng
        )
        max_inner_corr_err = float(np.max(np.abs(np.corrcoef(Z_inner, rowvar=False) - R_inner_target)))
        rho_inner_lkb_huang_re = float(stats.spearmanr(inner_mapped["PROSTATE__rectum"]["td50_mult"], inner_mapped["NSCLC__esophagus_acute_crt_huang2012"]["logit_re"]).statistic)
        assert max_inner_corr_err < 0.025 and rho_inner_lkb_huang_re < -0.40

        results["gates"]["gate6_site_iut_holm_openkbp_and_two_level_copula"] = {
            "h4_complete_oc_suite": h4_suite,
            "hierarchical_coupled_vp_smoke_test": vp_smoke,
            "wilcoxon_conditional_effect_size_sensitivity_3sites_pct": wilc_res,
            "wilcoxon_scope_note": "Conditional effect-size sensitivity under generic paired distributions (NOT full closed-loop MPC DGP simulation).",
            "two_level_copula_audit": {
                "archived_file": "copula_joint_20x20_audit.json",
                "level1_outer_epistemic_18_combos_min_eig": round(min_eig_all18, 6),
                "level1_outer_empirical_N": N_emp,
                "level1_outer_20x20_max_abs_corr_err": round(max_outer_corr_err, 5),
                "level1_outer_spearman_TD50pop_vs_Huang_beta1pop": round(rho_outer_lkb_huang, 4),
                "level2_inner_patient_5x5_min_eig_rho050": 0.5,
                "level2_inner_5x5_max_abs_corr_err": round(max_inner_corr_err, 5),
                "level2_inner_spearman_TD50mult_vs_Huang_random_intercept": round(rho_inner_lkb_huang_re, 4),
                "level2_no_unsupported_logistic_random_slopes": True,
                "level1_source_counts_exact": src_counts,
                "level1_implied_quantiles_csv": "level1_ntcp_implied_quantiles_16rows.csv",
                "level1_empirical_vs_analytical_tail_rel_gap_tolerance_pct": 5.0,
                "level1_empirical_vs_analytical_max_tail_rel_gap_pct": round(max_tail_rel_gap * 100.0, 3),
                "all_16_registry_rows_verified": True,
                "all_6_nonpooled_site_configs_verified": list(six_configs_oars.keys()),
                "nsclc_branch_2A_2B_zero_double_counting_verified": True,
                "registry_16_row_mapping_summary": registry_16_coverage,
            },
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        fwer_adv = h4_suite["site_level_iut_holm_procedure"]["adversarial_4site_mixed_null_FWER_with_veto_pct"]
        print(f"  -> Gate 6 PASSED (4-site mixed-null Holm-IUT FWER={fwer_adv:.2f}% <= 2.5%, 2-level copula err={max_outer_corr_err:.4f}/{max_inner_corr_err:.4f}, {results['gates']['gate6_site_iut_holm_openkbp_and_two_level_copula']['elapsed_sec']}s)", flush=True)

    # ------------------------------------------------------------------
    # GATE 7: CLEAN-ROOM 6-STATE STRUCTURAL CONSERVATION PROTOTYPE
    # ------------------------------------------------------------------
    if should_run(7):
        t0 = time.perf_counter()
        print("[Gate 7/7] Running Clean-Room 6-state conservation structural prototype...", flush=True)
        w_fig1c_approx = np.array([5.5, 0, 0, 0, 0, 0, 0, 5.1, 5.1, 5.1, 5.1, 5.1, 0, 0, 5.1, 16.2], dtype=np.float64)
        a_c = float(np.sum(w_fig1c_approx**2) / 3.0)
        b_c = float(np.sum(w_fig1c_approx))
        c_scale = (-b_c + np.sqrt(b_c**2 + 4.0 * a_c * 210.0)) / (2.0 * a_c)
        sched_approx = (c_scale * w_fig1c_approx).tolist()
        fu_proto_out = run_six_state_conservation_prototype(sched_approx)
        assert fu_proto_out["non_zero_days_1indexed"] == [1, 8, 9, 10, 11, 12, 15, 16]
        assert abs(fu_proto_out["BED3_Gy"] - 210.0) < 1e-10
        assert fu_proto_out["max_recomp_conservation_rel_err"] < 1e-14
        results["gates"]["gate7_six_state_structural_prototype"] = {
            "canonical_module_path": "rfie/benchmarks/fu2026_structural_prototype.py",
            "prototype_status": fu_proto_out["prototype_status"],
            "BED3_Gy": round(fu_proto_out["BED3_Gy"], 8),
            "non_zero_days_1indexed": fu_proto_out["non_zero_days_1indexed"],
            "approx_scaled_nonzero_doses_Gy": [round(d, 3) for d in sched_approx if d > 0],
            "max_recomp_conservation_rel_err": fu_proto_out["max_recomp_conservation_rel_err"],
            "future_acceptance_gate": "Faithful Fu et al. (2026) TCP & dose-vector replication is NOT claimed here; executes locally at Phase 0 Gate 9 via isolated external GPL-3.0 subprocess against anqif/opt_frac@2798c60.",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pass": True,
        }
        print(f"  -> Gate 7 PASSED ({results['gates']['gate7_six_state_structural_prototype']['elapsed_sec']}s)", flush=True)

    results["total_elapsed_sec"] = round(time.perf_counter() - t_start_all, 3)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RFIE Protocol v3.4.9a Pre-Registration Verification Suite")
    parser.add_argument("--gate", type=int, default=None, choices=[1, 2, 3, 4, 5, 6, 7], help="Run only a specific gate (1-7)")
    args = parser.parse_args()
    res = run_all(selected_gate=args.gate)
    if args.gate is None:
        with open(ROOT_DIR / "rfie_v3_4_9a_verification_results.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(f"\nALL REQUESTED GATES PASSED in {res['total_elapsed_sec']}s.", flush=True)
