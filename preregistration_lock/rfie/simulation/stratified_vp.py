"""
RFIE Protocol v3.4.9a — Site-Level IUT Holm Safety Audit, Asymptotic MaxSafe Tango,
Hoeffding-Conservative Binomial Caps & Synthetic OpenKBP Sampling-Design Proxy
==================================================================================
STATISTICAL GUARANTEES & EXPLICIT SCOPE:
  1. SITE-LEVEL IUT P-VALUE WITH EXPLICIT EMPTY-SET HANDLING:
       - If M_s is non-empty (HNSCC, NSCLC, GBM):
           p_s^IUT = max(p_{C1,s}, p_{C2,s}, max_{m in M_s} p_{C3,m}, max_{m in M_s} p_{C4,m}, I_{veto,s})
       - If M_s is empty (Prostate — no catastrophic CNS serial OARs):
           p_s^IUT = max(p_{C1,s}, p_{C2,s}, I_{veto,s})  (serial terms explicitly omitted).
     Preserves log10(p) via `scipy.stats.norm.logcdf` and `scipy.stats.binom.logcdf` so
     extremely small p-values never underflow to a misleading literal 0.0.
  2. ASYMPTOTIC VALIDITY PROOF FOR MAXSAFE TANGO (C1 & C3):
     For fixed strata g=1..G with positive weights w_g = n_g / V as V -> inf:
       - By Lindeberg-Feller CLT, sqrt(V)*(hat_Delta - bar_Delta) -> N(0, sigma_strat^2),
         where sigma_strat^2 = sum_g w_g*(p_{10,g} + p_{01,g} - Delta_g^2).
       - By Jensen's inequality (law of total variance):
         sigma_pooled^2 = bar_p_10 + bar_p_01 - bar_Delta^2
                        = sigma_strat^2 + sum_g w_g*(Delta_g - bar_Delta)^2 >= sigma_strat^2.
       - Under H0 boundary bar_Delta = d0, the pooled Tango (1998) constrained score variance
         converges in probability to sigma_pooled^2 >= sigma_strat^2; thus
         sigma_MaxSafe^2 = max(Var_strat_Tango, Var_pooled_Tango) * V -> sigma_MaxSafe^2 >= sigma_strat^2.
       - Hence lim sup_{V->inf} P_{H0}(p_MaxSafe <= alpha) <= alpha over the ENTIRE stratified
         null space. Because Tango (1998) and MaxSafe Tango are ASYMPTOTIC score tests (not exact
         finite-sample tests), overall FWER <= 2.5% is explicitly qualified as asymptotically valid
         for C1/C3 (and finite-sample Hoeffding-conservative for C2/C4), corroborated at V=2,000
         across prespecified adversarial stress profiles.
  3. HOEFFDING-CONSERVATIVE BINOMIAL-TAIL P-VALUES (C2 & C4):
     Hoeffding's (1956) Theorem 4 proves that for independent Bernoulli trials with fixed mean
     V*p_0, homogeneous BinomCDF(k; V, p_0) is a global upper bound on the Poisson-binomial lower
     tail whenever k <= V*p_0 - 1 (satisfied strictly: 200 <= 239 for C2; 16 <= 29 for C4).
     The 60x60 simplex grid check in Gate 6 serves purely as numerical corroboration of the theorem.
  4. PRIMARY vs. R=50 OUTER-EPISTEMIC DECISION RULE:
     Published MLE population parameters + Level 2 patient susceptibility define the PRIMARY
     confirmatory H4 IUT/Holm decision. The R=50 outer-epistemic replicates are strictly a
     prespecified secondary robustness sensitivity analysis and CANNOT alter the primary decision.
"""
import numpy as np
from scipy import stats


TIER_B_STRATA_N = np.array([667, 668, 665], dtype=np.int64)  # High, Moderate, Low (sum = 2,000)
LN10 = float(np.log(10.0))


def exact_poisson_binomial_cdf(k, strata_n, strata_p):
    """Exact discrete CDF P(sum_g Binom(n_g, p_g) <= k) via exact convolution."""
    pmf = np.array([1.0], dtype=np.float64)
    for n_s, p_s in zip(strata_n, strata_p):
        pmf = np.convolve(pmf, stats.binom.pmf(np.arange(n_s + 1), int(n_s), float(p_s)))
    return float(np.sum(pmf[:int(k) + 1]))


def stratified_maxsafe_tango_logp_and_p(n10_g, n01_g, strata_n, d0):
    """
    Fixed-stratum MaxSafe Tango asymptotic score test for H0: sum_g w_g * Delta_g >= d0.
    Reduces identically to the unstratified Tango (1998) asymptotic score test when G = 1
    (HNSCC Pure OpenKBP). Returns (pvals, log10_pvals) with zero underflow to literal 0.0.
    """
    n10_g = np.atleast_2d(np.asarray(n10_g, dtype=np.float64))
    n01_g = np.atleast_2d(np.asarray(n01_g, dtype=np.float64))
    strata_n = np.asarray(strata_n, dtype=np.float64)
    V_tot = float(np.sum(strata_n))
    w = strata_n / V_tot
    n_g = strata_n[None, :]

    f10_g = n10_g / n_g
    f01_g = n01_g / n_g
    d_hat_g = f10_g - f01_g
    d_hat = np.sum(w[None, :] * d_hat_g, axis=1)

    # Pooled Tango (1998) constrained score variance at boundary d0
    f10 = np.sum(n10_g, axis=1) / V_tot
    f01 = np.sum(n01_g, axis=1) / V_tot
    B = -f10 - f01 + (2.0 - f10 + f01) * d0
    C = -f01 * d0 * (1.0 - d0)
    q01_p = np.clip((-B + np.sqrt(np.maximum(0.0, B * B - 8.0 * C))) / 4.0, 0.0, 1.0 - d0)
    var_pooled = np.maximum(1e-12, (2.0 * q01_p + d0 * (1.0 - d0)) / V_tot)

    if len(strata_n) == 1:
        z = (d_hat - d0) / np.sqrt(var_pooled)
        return stats.norm.cdf(z), stats.norm.logcdf(z) / LN10

    # Stratified Tango-projected variance across fixed strata
    d0_g = np.clip(d_hat_g + (d0 - d_hat)[:, None], -0.999, 0.999)
    f_pos = np.where(d0_g >= 0, f10_g, f01_g)
    f_neg = np.where(d0_g >= 0, f01_g, f10_g)
    ad0 = np.abs(d0_g)
    Bg = -f_pos - f_neg + (2.0 - f_pos + f_neg) * ad0
    Cg = -f_neg * ad0 * (1.0 - ad0)
    q_neg_g = np.clip((-Bg + np.sqrt(np.maximum(0.0, Bg * Bg - 8.0 * Cg))) / 4.0, 0.0, 1.0 - ad0)
    var_strat = np.maximum(1e-12, np.sum((w[None, :] ** 2) * ((2.0 * q_neg_g + ad0 * (1.0 - ad0)) / n_g), axis=1))

    var_safe = np.maximum(var_strat, var_pooled)
    z = (d_hat - d0) / np.sqrt(var_safe)
    return stats.norm.cdf(z), stats.norm.logcdf(z) / LN10


def compute_site_iut_pvalue(log10_p_c1, k_mpc_comp, V, log10_p_c3_list=None, k_mpc_ser_list=None, delta_hat_ser_list=None):
    """
    Construct one site-level IUT p-value and log10(p) with explicit empty-set handling:
      - If M_s is empty (Prostate): max(p_C1, p_C2, I_veto) — serial terms explicitly omitted.
      - If M_s is non-empty:        max(p_C1, p_C2, max_m p_C3,m, max_m p_C4,m, I_veto).
    Works strictly in log10-space so small p-values never underflow to literal 0.0!
    """
    log10_p_c2 = float(stats.binom.logcdf(k_mpc_comp, V, 0.12) / LN10)
    log10_parts = [float(log10_p_c1), log10_p_c2]
    if k_mpc_comp / V > 0.10:
        log10_parts.append(0.0)  # veto -> p = 1.0 (log10_p = 0.0)

    if log10_p_c3_list:
        for lp3, k_ser, d_ser in zip(log10_p_c3_list, k_mpc_ser_list, delta_hat_ser_list):
            lp4 = float(stats.binom.logcdf(k_ser, V, 0.015) / LN10)
            log10_parts.extend([float(lp3), lp4])
            if d_ser > 0.005 or (k_ser / V) > 0.010:
                log10_parts.append(0.0)

    log10_iut = float(max(log10_parts))
    p_iut = float(10.0 ** log10_iut) if log10_iut > -300.0 else 0.0
    p_display = f"{p_iut:.6g}" if log10_iut >= -16.0 else f"<1e-16 (log10_p={log10_iut:.2f})"
    return {
        "p_iut_float": p_iut,
        "log10_p_iut": log10_iut,  # Full unrounded float64 preserved for ALL threshold decisions!
        "log10_p_iut_display": round(log10_iut, 4),
        "p_iut_display": p_display,
        "serial_components_included": bool(log10_p_c3_list),
    }


def run_complete_h4_oc_suite(rng, M_stress=15000, M_iut=20000):
    """
    Comprehensive Gate 6 H4 verification suite:
      A. Hoeffding (1956) Theorem 4 numerical corroboration (60x60 simplex grid) for C2 & C4.
      B. Finite-sample (V=2,000) adversarial boundary-null & power checks for MaxSafe Tango (C1 & C3, incl. ultra-sparse p01=0).
      C. Synthetic OpenKBP sampling-design proxy OC (150-case illustrative pool, i.i.d. uniform w/ replacement).
      D. Adversarial 4-site mixed-null Holm-on-IUT FWER check (M=20,000).
    """
    V = int(np.sum(TIER_B_STRATA_N))
    alpha_step1 = 0.025 / 4.0  # 0.00625
    mcse_stress = np.sqrt(alpha_step1 * (1.0 - alpha_step1) / M_stress)

    # --- A. HOEFFDING-CONSERVATIVE BINOMIAL-TAIL CORROBORATION (C2 & C4) ---
    hoeffding_audit = {}
    for label, p0, p_veto, p_fav, ps_fav in [
        ("C2_composite_p0_12pct", 0.12, 0.10, 0.08, (0.02, 0.07, (0.08 * V - 667 * 0.02 - 668 * 0.07) / 665)),
        ("C4_serial_p0_1.5pct", 0.015, 0.010, 0.005, (0.001, 0.004, (0.005 * V - 667 * 0.001 - 668 * 0.004) / 665)),
    ]:
        ks = np.arange(V + 1)
        pvals_b = stats.binom.cdf(ks, V, p0)
        k_alpha = int(ks[pvals_b <= alpha_step1].max())
        k_veto = int(np.floor(p_veto * V))
        k_crit = min(k_alpha, k_veto)
        assert k_crit <= int(V * p0) - 1  # Strict Hoeffding (1956) Theorem 4 applicability condition!
        hom_cdf = float(stats.binom.cdf(k_crit, V, p0))

        # 60x60 grid + corners numerical corroboration of Hoeffding Theorem 4
        max_grid = 0.0
        worst_pt = None
        grid = np.linspace(0.0, min(1.0, p0 * V / 665.0), 60)
        for p1 in grid:
            for p2 in grid:
                p3 = (p0 * V - 667 * p1 - 668 * p2) / 665.0
                if 0.0 <= p3 <= 1.0:
                    c = exact_poisson_binomial_cdf(k_crit, TIER_B_STRATA_N, (p1, p2, p3))
                    if c > max_grid:
                        max_grid, worst_pt = c, (p1, p2, p3)
        for pt in [(p0, p0, p0), (0.0, 0.0, p0 * V / 665.0), (p0 * V / 667.0, 0.0, 0.0)]:
            c = exact_poisson_binomial_cdf(k_crit, TIER_B_STRATA_N, pt)
            if c > max_grid:
                max_grid, worst_pt = c, pt
        assert max_grid <= hom_cdf + 1e-12 and hom_cdf <= alpha_step1
        pow_hom = float(stats.binom.cdf(k_crit, V, p_fav)) * 100.0
        pow_strat = exact_poisson_binomial_cdf(k_crit, TIER_B_STRATA_N, ps_fav) * 100.0
        hoeffding_audit[label] = {
            "pvalue_classification": "Hoeffding-conservative Binomial-tail p-value (exact Binomial CDF used as worst-case bound over heterogeneous Poisson-binomial profiles)",
            "hoeffding_theorem4_condition_k_le_np0_minus_1": f"{k_crit} <= {int(V * p0) - 1} (SATISFIED)",
            "k_crit_at_alpha00625_and_veto": k_crit,
            "hoeffding_upper_bound_binom_cdf_pct": round(hom_cdf * 100.0, 4),
            "numerical_corroboration_60x60_grid_max_pb_cdf_pct": round(max_grid * 100.0, 4),
            "grid_corroboration_max_point": [round(x, 5) for x in worst_pt],
            "power_favorable_homogeneous_pct": round(pow_hom, 2),
            "power_favorable_stratified_pct": round(pow_strat, 2),
        }

    # --- B. TIER B MAXSAFE TANGO ASYMPTOTIC SCORE FINITE-SAMPLE STRESS TESTS (C1 & C3, INCL. ULTRA-SPARSE) ---
    c1_c3_stress = {"C1_composite_d0_2pct": {}, "C3_serial_d0_1pct": {}}
    c1_cases = [
        ("null_homogeneous_disc4pct",         True,  [(0.03, 0.030, 0.010), (0.03, 0.030, 0.010), (0.03, 0.030, 0.010)]),
        ("null_mild_hetero_1_3_8pct",         True,  [(0.01, 0.0075, 0.0025), (0.03, 0.0225, 0.0075), (0.08, 0.06008, 0.01992)]),
        ("null_extreme_low_only_0_0_18pct",   True,  [(0.00, 0.000, 0.000), (0.01, 0.000, 0.000), (0.10, 0.12015, 0.06000)]),
        ("null_opposing_signs_m2_p2_p6pct",   True,  [(0.02, 0.010, 0.030), (0.04, 0.030, 0.010), (0.10, 0.08018, 0.02000)]),
        ("null_extreme_opposing_m4_0_p10pct", True,  [(0.02, 0.010, 0.050), (0.03, 0.020, 0.020), (0.12, 0.12030, 0.02000)]),
        ("power_Delta0_disc4pct_hetero",      False, [(0.01, 0.005, 0.005), (0.03, 0.015, 0.015), (0.08, 0.040, 0.040)]),
        ("power_Delta0_disc6pct_hetero",      False, [(0.01, 0.005, 0.005), (0.03, 0.025, 0.025), (0.09, 0.060, 0.060)]),
    ]
    c3_cases = [
        ("null_homogeneous_sparse_disc1.5pct",   True,  [(0.002, 0.0125, 0.0025), (0.002, 0.0125, 0.0025), (0.002, 0.0125, 0.0025)]),
        ("null_ultra_sparse_p01_zero_hom",       True,  [(0.000, 0.0100, 0.0000), (0.000, 0.0100, 0.0000), (0.000, 0.0100, 0.0000)]),
        ("null_low_concentrated_0_0.5_4pct",     True,  [(0.000, 0.000, 0.000), (0.001, 0.0035, 0.0015), (0.005, 0.03406, 0.00600)]),
        ("null_extreme_low_only_0_0_3pct_p01_0", True,  [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (0.005, 0.030075, 0.0000)]),
        ("null_opposing_m0.5_0_p3.5pct",         True,  [(0.002, 0.001, 0.006), (0.003, 0.002, 0.002), (0.010, 0.03812, 0.00300)]),
        ("power_Delta0_disc0.8pct_hetero",       False, [(0.000, 0.0005, 0.0005), (0.002, 0.003, 0.003), (0.006, 0.0085, 0.0085)]),
        ("power_Delta0_disc1.2pct_hetero",       False, [(0.001, 0.0008, 0.0008), (0.003, 0.004, 0.004), (0.008, 0.0132, 0.0132)]),
    ]
    for grp_key, d0, case_list in [("C1_composite_d0_2pct", 0.02, c1_cases), ("C3_serial_d0_1pct", 0.010, c3_cases)]:
        for cname, is_null, s_probs in case_list:
            n10_g = np.zeros((M_stress, 3)); n01_g = np.zeros((M_stress, 3))
            for g, (n_s, (p11, p10, p01)) in enumerate(zip(TIER_B_STRATA_N, s_probs)):
                dr = rng.multinomial(int(n_s), [p11, p10, p01, 1.0 - p11 - p10 - p01], size=M_stress)
                n10_g[:, g] = dr[:, 1]; n01_g[:, g] = dr[:, 2]
            pvals, _ = stratified_maxsafe_tango_logp_and_p(n10_g, n01_g, TIER_B_STRATA_N, d0=d0)
            rej = float(np.mean(pvals <= alpha_step1))
            if is_null:
                assert rej <= alpha_step1 + 3.0 * mcse_stress, f"{grp_key} {cname} exceeded bound: {rej}"
            else:
                assert rej >= 0.84, f"{grp_key} {cname} underpowered: {rej}"
            c1_c3_stress[grp_key][cname] = {"rejection_rate_pct": round(rej * 100.0, 3), "is_boundary_null": is_null}

    # --- C. SYNTHETIC OPENKBP SAMPLING-DESIGN PROXY OC (ILLUSTRATIVE 150-CASE POOL, NOT RAW OPENKBP DATA) ---
    N_okbp = 150
    case_disc_c1 = np.linspace(0.005, 0.075, N_okbp)
    case_p11_c1 = np.linspace(0.005, 0.055, N_okbp)
    case_disc_c3 = np.linspace(0.000, 0.016, N_okbp)
    M_okbp = 5000

    def sim_openkbp_proxy_2stage(p10_c, p01_c, d0):
        idx = rng.integers(0, N_okbp, size=(M_okbp, V))
        u = rng.random(size=(M_okbp, V))
        n10 = np.sum(u < p10_c[idx], axis=1, keepdims=True)
        n01 = np.sum((u >= p10_c[idx]) & (u < p10_c[idx] + p01_c[idx]), axis=1, keepdims=True)
        pvals, _ = stratified_maxsafe_tango_logp_and_p(n10, n01, np.array([V]), d0=d0)
        return float(np.mean(pvals <= alpha_step1)) * 100.0

    okbp_c1_pow = sim_openkbp_proxy_2stage(case_disc_c1 / 2.0, case_disc_c1 / 2.0, d0=0.02)
    p10_c1_null = np.clip(case_disc_c1 / 2.0 + 0.01, 0.0, 0.9)
    p01_c1_null = np.clip(case_disc_c1 / 2.0 - 0.01, 0.0, 0.9)
    p10_c1_null += (0.02 - float(np.mean(p10_c1_null - p01_c1_null)))
    okbp_c1_null = sim_openkbp_proxy_2stage(p10_c1_null, p01_c1_null, d0=0.02)

    okbp_c3_pow = sim_openkbp_proxy_2stage(case_disc_c3 / 2.0, case_disc_c3 / 2.0, d0=0.010)
    okbp_c3_null = sim_openkbp_proxy_2stage(np.linspace(0.002, 0.022, N_okbp), np.full(N_okbp, 0.002), d0=0.010)
    assert okbp_c1_pow >= 94.0 and okbp_c1_null <= 1.0 and okbp_c3_pow >= 93.0 and okbp_c3_null <= 1.0

    openkbp_proxy_oc = {
        "classification": "SYNTHETIC_OPENKBP_SAMPLING_DESIGN_PROXY_NOT_RAW_OPENKBP_DATA",
        "sampling_design": "Unstratified i.i.d. uniform sampling with replacement (unstratified Tango 1998 asymptotic score test; NO 667/668/665 strata)",
        "illustrative_pool_size": N_okbp,
        "M_two_stage_reps": M_okbp,
        "C1_composite_power_Delta0_mean_disc4pct": round(okbp_c1_pow, 2),
        "C1_composite_boundary_null_Delta_plus2pct": round(okbp_c1_null, 3),
        "C3_serial_power_Delta0_mean_disc0.8pct": round(okbp_c3_pow, 2),
        "C3_serial_boundary_null_Delta_plus1pct": round(okbp_c3_null, 3),
    }

    # --- D. ADVERSARIAL 4-SITE MIXED-NULL HOLM-ON-IUT FWER CORROBORATION (M = 20,000) ---
    dr1 = rng.multinomial(V, [0.03, 0.03, 0.01, 0.93], size=M_iut)
    p_s1, _ = stratified_maxsafe_tango_logp_and_p(dr1[:, 1:2], dr1[:, 2:3], np.array([V]), d0=0.02)

    n10_s2 = np.zeros((M_iut, 3)); n01_s2 = np.zeros((M_iut, 3))
    for g, (n_s, (p11, p10, p01)) in enumerate(zip(TIER_B_STRATA_N, [(0.002, 0.001, 0.006), (0.003, 0.002, 0.002), (0.010, 0.03812, 0.00300)])):
        dr = rng.multinomial(int(n_s), [p11, p10, p01, 1.0 - p11 - p10 - p01], size=M_iut)
        n10_s2[:, g] = dr[:, 1]; n01_s2[:, g] = dr[:, 2]
    p_s2_raw, _ = stratified_maxsafe_tango_logp_and_p(n10_s2, n01_s2, TIER_B_STRATA_N, d0=0.010)
    veto_s2 = ((np.sum(n10_s2, axis=1) - np.sum(n01_s2, axis=1)) / V > 0.005).astype(np.float64)
    p_s2 = np.maximum(p_s2_raw, veto_s2)

    k_s3 = rng.binomial(V, 0.12, size=M_iut)
    p_s3_raw = stats.binom.cdf(k_s3, V, 0.12)
    p_s3 = np.maximum(p_s3_raw, (k_s3 / V > 0.10).astype(np.float64))

    k_s4 = rng.binomial(V, 0.015, size=M_iut)
    p_s4_raw = stats.binom.cdf(k_s4, V, 0.015)
    p_s4 = np.maximum(p_s4_raw, (k_s4 / V > 0.010).astype(np.float64))

    fwer_with_veto = float(np.mean(np.min(np.column_stack([p_s1, p_s2, p_s3, p_s4]), axis=1) <= alpha_step1)) * 100.0
    fwer_no_veto = float(np.mean(np.min(np.column_stack([p_s1, p_s2_raw, p_s3_raw, p_s4_raw]), axis=1) <= alpha_step1)) * 100.0
    assert fwer_with_veto <= 2.5 and fwer_no_veto <= 2.5

    return {
        "site_level_iut_holm_procedure": {
            "formula_nonempty_Ms": "p_s^IUT = max(p_{C1,s}, p_{C2,s}, max_{m in M_s} p_{C3,m}, max_{m in M_s} p_{C4,m}, I_{veto,s})",
            "formula_empty_Ms_prostate": "p_s^IUT = max(p_{C1,s}, p_{C2,s}, I_{veto,s})  [serial terms omitted]",
            "fwer_guarantee_scope": "Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998 asymptotic score tests); finite-sample Hoeffding-conservative for C2/C4, corroborated at V=2,000 across prespecified stress profiles.",
            "primary_vs_R50_decision_rule": "Primary H4 decisions use published MLE population NTCP parameters + Level 2 patient susceptibility ONLY; R=50 outer-epistemic draws are strictly a secondary sensitivity analysis and CANNOT alter the primary decision.",
            "holm_alpha_FWER_pct": 2.5,
            "site_specific_safety_claims_permitted": True,
            "adversarial_4site_mixed_null_M": M_iut,
            "adversarial_4site_mixed_null_FWER_with_veto_pct": round(fwer_with_veto, 3),
            "adversarial_4site_mixed_null_FWER_pure_pvals_pct": round(fwer_no_veto, 3),
        },
        "hoeffding_conservative_absolute_caps_corroboration": hoeffding_audit,
        "tier_b_maxsafe_tango_asymptotic_stress_C1_and_C3": c1_c3_stress,
        "hnscc_openkbp_synthetic_sampling_design_proxy_oc": openkbp_proxy_oc,
    }


def run_hierarchical_coupled_vp_smoke_test(tier_b_archetypes, prostate_registry_specs, sample_outer_fn, map_outer_fn, sample_inner_fn, rng):
    """
    Two-Level Hierarchical Coupled 2,000-VP Smoke Test (Prostate Tier B; M_s empty -> serial omitted).
    EXPLICITLY NOT AN MPC CONTROLLER VALIDATION AND NOT THE FULL PHASE 4 R=50 ANALYSIS!
    Preserves log10_p so small p-values never underflow to literal 0.0.
    """
    V = int(np.sum(TIER_B_STRATA_N))
    stratum_labels = (["High_Sparing"] * int(TIER_B_STRATA_N[0])
                      + ["Moderate_Sparing"] * int(TIER_B_STRATA_N[1])
                      + ["Low_Sparing"] * int(TIER_B_STRATA_N[2]))
    organ_specs = [dict(sp, tb_key=f"PROSTATE_{sp['organ_id']}") for sp in prostate_registry_specs]
    s_mats = {sp["name"]: np.array([tier_b_archetypes[sp["tb_key"]][st]["s_Ok"] for st in stratum_labels], dtype=np.float64)
              for sp in organ_specs}

    inner_re, _, _ = sample_inner_fn(V, organ_specs, rho_pat=0.50, sigma_pat=0.08, sigma_logit=0.40, rng=rng)
    c_proxy = np.clip(rng.normal(0.995, 0.015, size=V), 0.95, 1.04)

    def eval_cohort(pop_params, scale_vec):
        breach = np.zeros(V, dtype=bool)
        for sp in organ_specs:
            nm = sp["name"]
            s_m = s_mats[nm]
            D_ref = (78.0 * scale_vec)[:, None]
            Q_ref = (39.0 * (2.0 * scale_vec) ** 2)[:, None]
            bed_m = s_m * D_ref + (s_m ** 2) * (Q_ref / sp["rho_O"])
            eqd2_m = bed_m / (1.0 + 2.0 / sp["rho_O"])
            n_pop = pop_params[nm]["n_pop"]
            m_pop = pop_params[nm]["m_pop"]
            td50_v = pop_params[nm]["TD50_pop"] * inner_re[nm]["td50_mult"]
            geud = np.power(np.mean(np.power(np.maximum(0.0, eqd2_m), 1.0 / n_pop), axis=1), n_pop)
            ntcp = stats.norm.cdf((geud - td50_v) / (m_pop * td50_v))
            breach |= (ntcp > sp["tau"])
        return breach

    def summarize_iut(pop_params):
        bs_all = eval_cohort(pop_params, np.ones(V))
        bp_all = eval_cohort(pop_params, c_proxy)
        n10_g, n01_g = [], []
        idx0 = 0
        s_rates = {}
        for sname, n_s in zip(["High_Sparing", "Moderate_Sparing", "Low_Sparing"], TIER_B_STRATA_N):
            sl = slice(idx0, idx0 + int(n_s))
            bs, bp = bs_all[sl], bp_all[sl]
            n10_g.append(int(np.sum(bp & (~bs))))
            n01_g.append(int(np.sum((~bp) & bs)))
            s_rates[sname] = {
                "N": int(n_s),
                "static_breach_rate": round(float(np.mean(bs)), 4),
                "proxy_perturbation_breach_rate": round(float(np.mean(bp)), 4),
                "discordant_rate": round(float(np.mean(bs != bp)), 4),
            }
            idx0 += int(n_s)
        _, lp_c1 = stratified_maxsafe_tango_logp_and_p(np.array([n10_g]), np.array([n01_g]), TIER_B_STRATA_N, d0=0.02)
        iut = compute_site_iut_pvalue(float(lp_c1[0]), int(np.sum(bp_all)), V)  # M_s empty -> serial omitted!
        return s_rates, iut, float(np.mean(bs_all))

    mle_pop = {sp["name"]: {"TD50_pop": sp["TD50"], "m_pop": sp["m"], "n_pop": sp["n"]} for sp in organ_specs}
    stratum_rates, mle_iut, _ = summarize_iut(mle_pop)
    assert stratum_rates["Low_Sparing"]["static_breach_rate"] > stratum_rates["High_Sparing"]["static_breach_rate"]
    assert mle_iut["log10_p_iut"] < -2.0  # Preserves exact log10_p instead of literal 0.0!

    R_smoke = 10
    Z_out, _ = sample_outer_fn(R_smoke, len(organ_specs), -0.3, 0.50, 0.30, rng)
    out_mapped = map_outer_fn(Z_out, organ_specs)
    outer_static_rates = []
    outer_iut_log10p = []
    outer_clear_step1 = 0
    for r in range(R_smoke):
        pop_r = {sp["name"]: {"TD50_pop": float(out_mapped[sp["name"]]["TD50_pop"][r]),
                              "m_pop": float(out_mapped[sp["name"]]["m_pop"][r]),
                              "n_pop": float(out_mapped[sp["name"]]["n_pop"][r])} for sp in organ_specs}
        _, iut_r, sr_r = summarize_iut(pop_r)
        outer_static_rates.append(sr_r)
        outer_iut_log10p.append(iut_r["log10_p_iut"])
        if iut_r["log10_p_iut"] <= float(np.log10(0.00625)):
            outer_clear_step1 += 1

    return {
        "classification": "COUPLED_2000_VP_HIERARCHICAL_SMOKE_TEST_RANDOM_DOSE_PROXY_NOT_MPC_VALIDATION",
        "site_demo": "PROSTATE_TierB_TwoLevel_Hierarchical_SmokeTest (M_s empty: serial components omitted)",
        "V_total": V,
        "level1_outer_smoke_reps": R_smoke,
        "planned_phase4_outer_sensitivity_reps": 50,
        "level2_inner_patient_susceptibility": {"sigma_pat_LKB": 0.08, "rho_pat": 0.50, "tag": "PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION"},
        "mle_stratum_realized_rates": stratum_rates,
        "mle_site_level_IUT": mle_iut,
        "outer_smoke_static_breach_rate_range": [round(min(outer_static_rates), 4), round(max(outer_static_rates), 4)],
        "outer_smoke_iut_log10p_range_display": [round(min(outer_iut_log10p), 4), round(max(outer_iut_log10p), 4)],
        "unrounded_log10p_used_for_all_decisions": True,
        "outer_smoke_clear_at_alpha00625_count": f"{outer_clear_step1}/{R_smoke}",
    }
