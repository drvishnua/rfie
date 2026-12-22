"""RFIE Protocol v3.4.9a — H4 Operating Characteristics & Adversarial Stress Suite."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

TIER_B_STRATA_N: NDArray[np.int64] = np.array([667, 668, 665], dtype=np.int64)
LN10: float = float(np.log(10.0))


def exact_poisson_binomial_cdf(
    k: int,
    strata_n: Sequence[int] | NDArray[np.int64],
    strata_p: Sequence[float] | tuple[float, ...],
) -> float:
    """Compute exact discrete CDF P(sum_g Binom(n_g, p_g) <= k) via convolution."""
    pmf = np.array([1.0], dtype=np.float64)
    for n_s, p_s in zip(strata_n, strata_p, strict=True):
        binom_pmf = stats.binom.pmf(np.arange(int(n_s) + 1), int(n_s), float(p_s))
        pmf = np.convolve(pmf, binom_pmf)
    return float(np.sum(pmf[: int(k) + 1]))


def stratified_maxsafe_tango_logp_and_p(
    n10_g: NDArray[Any] | Sequence[Sequence[float]] | Sequence[Sequence[int]],
    n01_g: NDArray[Any] | Sequence[Sequence[float]] | Sequence[Sequence[int]],
    strata_n: NDArray[Any] | Sequence[int],
    d0: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fixed-stratum MaxSafe Tango score heuristic (NOT a uniform analytical supremum proof).

    Uses max(var_strat, var_pooled) as a conservative plug-in heuristic corroborated by
    finite multi-stratum stress tests and bounded numerical supremum audits (M-05).
    """
    arr10 = np.atleast_2d(np.asarray(n10_g, dtype=np.float64))
    arr01 = np.atleast_2d(np.asarray(n01_g, dtype=np.float64))
    sn = np.asarray(strata_n, dtype=np.float64)
    v_tot = float(np.sum(sn))
    w = sn / v_tot
    n_g = sn[None, :]

    f10_g = arr10 / n_g
    f01_g = arr01 / n_g
    d_hat_g = f10_g - f01_g
    d_hat = np.sum(w[None, :] * d_hat_g, axis=1)

    f10 = np.sum(arr10, axis=1) / v_tot
    f01 = np.sum(arr01, axis=1) / v_tot
    b_coef = -f10 - f01 + (2.0 - f10 + f01) * d0
    c_coef = -f01 * d0 * (1.0 - d0)
    disc_p = np.sqrt(np.maximum(0.0, b_coef * b_coef - 8.0 * c_coef))
    q01_p = np.clip((-b_coef + disc_p) / 4.0, 0.0, 1.0 - d0)
    var_pooled = np.maximum(1e-12, (2.0 * q01_p + d0 * (1.0 - d0)) / v_tot)

    if len(sn) == 1:
        z = (d_hat - d0) / np.sqrt(var_pooled)
        return (
            np.asarray(stats.norm.cdf(z), dtype=np.float64),
            np.asarray(stats.norm.logcdf(z) / LN10, dtype=np.float64),
        )

    d0_g = np.clip(d_hat_g + (d0 - d_hat)[:, None], -0.999, 0.999)
    f_pos = np.where(d0_g >= 0, f10_g, f01_g)
    f_neg = np.where(d0_g >= 0, f01_g, f10_g)
    ad0 = np.abs(d0_g)
    bg = -f_pos - f_neg + (2.0 - f_pos + f_neg) * ad0
    cg = -f_neg * ad0 * (1.0 - ad0)
    disc_g = np.sqrt(np.maximum(0.0, bg * bg - 8.0 * cg))
    q_neg_g = np.clip((-bg + disc_g) / 4.0, 0.0, 1.0 - ad0)
    per_stratum = (2.0 * q_neg_g + ad0 * (1.0 - ad0)) / n_g
    var_strat = np.maximum(1e-12, np.sum((w[None, :] ** 2) * per_stratum, axis=1))
    var_safe = np.maximum(var_strat, var_pooled)
    z = (d_hat - d0) / np.sqrt(var_safe)
    return (
        np.asarray(stats.norm.cdf(z), dtype=np.float64),
        np.asarray(stats.norm.logcdf(z) / LN10, dtype=np.float64),
    )


def sequential_holm_fwer(
    pvals: NDArray[np.float64], alpha: float, true_null_mask: NDArray[np.bool_]
) -> float:
    """True sequential Holm-Bonferroni FWER counting ONLY true-null rejections (M-05)."""
    p = np.atleast_2d(np.asarray(pvals, dtype=np.float64))
    mask = np.asarray(true_null_mask, dtype=bool)
    m = p.shape[1]
    order = np.argsort(p, axis=1)
    p_sorted = np.take_along_axis(p, order, axis=1)
    thr = float(alpha) / np.arange(m, 0, -1, dtype=np.float64)
    rej_sorted = np.cumprod((p_sorted <= thr[None, :]).astype(np.int8), axis=1).astype(bool)
    rej_orig = np.zeros_like(rej_sorted, dtype=bool)
    np.put_along_axis(rej_orig, order, rej_sorted, axis=1)
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.any(rej_orig[:, mask], axis=1)))


def compute_site_iut_pvalue(
    log10_p_c1: float,
    k_mpc_comp: int,
    v_patients: int,
    log10_p_c3_list: Sequence[float] | NDArray[Any] | None = None,
    k_mpc_ser_list: Sequence[int] | NDArray[Any] | None = None,
    delta_hat_ser_list: Sequence[float] | NDArray[Any] | None = None,
) -> dict[str, Any]:
    """Compute site-level IUT p-value in log10 space with empty-M_s omission for Prostate."""
    log10_p_c2 = float(stats.binom.logcdf(k_mpc_comp, v_patients, 0.12) / LN10)
    log10_parts = [float(log10_p_c1), log10_p_c2]
    if k_mpc_comp / v_patients > 0.10:
        log10_parts.append(0.0)

    if (
        log10_p_c3_list is not None
        and k_mpc_ser_list is not None
        and delta_hat_ser_list is not None
        and len(log10_p_c3_list) > 0
    ):
        for lp3, k_ser, d_ser in zip(
            log10_p_c3_list, k_mpc_ser_list, delta_hat_ser_list, strict=True
        ):
            lp4 = float(stats.binom.logcdf(k_ser, v_patients, 0.015) / LN10)
            log10_parts.extend([float(lp3), lp4])
            if d_ser > 0.005 or (k_ser / v_patients) > 0.010:
                log10_parts.append(0.0)

    log10_iut = float(max(log10_parts))
    p_iut = float(10.0**log10_iut) if log10_iut > -300.0 else 0.0
    p_display = f"{p_iut:.6g}" if log10_iut >= -16.0 else f"<1e-16 (log10_p={log10_iut:.2f})"
    return {
        "p_iut_float": p_iut,
        "log10_p_iut": log10_iut,
        "log10_p_iut_display": round(log10_iut, 4),
        "p_iut_display": p_display,
        "serial_components_included": log10_p_c3_list is not None and len(log10_p_c3_list) > 0,
    }


def _run_hoeffding_audit(v_tot: int, alpha_step1: float) -> dict[str, Any]:
    """Numerical corroboration of Hoeffding Theorem 4 bounds for C2 and C4."""
    hoeffding_audit: dict[str, Any] = {}
    specs = [
        (
            "C2_composite_p0_12pct",
            0.12,
            0.10,
            0.08,
            (0.02, 0.07, (0.08 * v_tot - 667 * 0.02 - 668 * 0.07) / 665),
        ),
        (
            "C4_serial_p0_1.5pct",
            0.015,
            0.010,
            0.005,
            (0.001, 0.004, (0.005 * v_tot - 667 * 0.001 - 668 * 0.004) / 665),
        ),
    ]
    for label, p0, p_veto, p_fav, ps_fav in specs:
        ks = np.arange(v_tot + 1)
        pvals_b = stats.binom.cdf(ks, v_tot, p0)
        k_alpha = int(ks[pvals_b <= alpha_step1].max())
        k_crit = min(k_alpha, int(np.floor(p_veto * v_tot)))
        assert k_crit <= int(v_tot * p0) - 1
        hom_cdf = float(stats.binom.cdf(k_crit, v_tot, p0))

        max_grid = 0.0
        worst_pt: tuple[float, float, float] = (p0, p0, p0)
        grid = np.linspace(0.0, min(1.0, p0 * v_tot / 665.0), 60)
        for p1 in grid:
            for p2 in grid:
                p3 = (p0 * v_tot - 667 * p1 - 668 * p2) / 665.0
                if 0.0 <= p3 <= 1.0:
                    c = exact_poisson_binomial_cdf(
                        k_crit, TIER_B_STRATA_N, (float(p1), float(p2), float(p3))
                    )
                    if c > max_grid:
                        max_grid, worst_pt = c, (float(p1), float(p2), float(p3))
        corners = [
            (p0, p0, p0),
            (0.0, 0.0, p0 * v_tot / 665.0),
            (p0 * v_tot / 667.0, 0.0, 0.0),
        ]
        for pt in corners:
            c = exact_poisson_binomial_cdf(k_crit, TIER_B_STRATA_N, pt)
            if c > max_grid:
                max_grid, worst_pt = c, pt
        assert max_grid <= hom_cdf + 1e-12 and hom_cdf <= alpha_step1
        pow_hom = float(stats.binom.cdf(k_crit, v_tot, p_fav)) * 100.0
        pow_strat = exact_poisson_binomial_cdf(k_crit, TIER_B_STRATA_N, ps_fav) * 100.0
        hoeffding_audit[label] = {
            "pvalue_classification": "Hoeffding-conservative Binomial-tail p-value",
            "hoeffding_theorem4_condition_k_le_np0_minus_1": f"{k_crit} <= {int(v_tot * p0) - 1} (SATISFIED)",  # noqa: E501
            "k_crit_at_alpha00625_and_veto": k_crit, "hoeffding_upper_bound_binom_cdf_pct": round(hom_cdf * 100.0, 4),  # noqa: E501
            "numerical_corroboration_60x60_grid_max_pb_cdf_pct": round(max_grid * 100.0, 4),
            "grid_corroboration_max_point": [round(x, 5) for x in worst_pt],
            "power_favorable_homogeneous_pct": round(pow_hom, 2), "power_favorable_stratified_pct": round(pow_strat, 2),  # noqa: E501
        }
    return hoeffding_audit


def run_complete_h4_oc_suite(
    rng: np.random.Generator | None = None,
    M_stress: int = 15000,
    M_iut: int = 20000,
) -> dict[str, Any]:
    """Run Gate 6 H4 verification: Hoeffding C2/C4, MaxSafe Tango C1/C3, OpenKBP OC, IUT Holm."""
    if rng is None:
        rng = np.random.default_rng(202604)
    v_tot = int(np.sum(TIER_B_STRATA_N))
    alpha_step1 = 0.025 / 4.0
    mcse_stress = float(np.sqrt(alpha_step1 * (1.0 - alpha_step1) / M_stress))
    hoeffding_audit = _run_hoeffding_audit(v_tot, alpha_step1)

    c1_cases = [
        ("null_homogeneous_disc4pct", True, [(0.03, 0.030, 0.010)] * 3),
        ("null_mild_hetero_1_3_8pct", True, [(0.01, 0.0075, 0.0025), (0.03, 0.0225, 0.0075), (0.08, 0.06008, 0.01992)]),  # noqa: E501
        ("null_extreme_low_only_0_0_18pct", True, [(0.00, 0.000, 0.000), (0.01, 0.000, 0.000), (0.10, 0.12015, 0.06000)]),  # noqa: E501
        ("null_opposing_signs_m2_p2_p6pct", True, [(0.02, 0.010, 0.030), (0.04, 0.030, 0.010), (0.10, 0.08018, 0.02000)]),  # noqa: E501
        ("null_extreme_opposing_m4_0_p10pct", True, [(0.02, 0.010, 0.050), (0.03, 0.020, 0.020), (0.12, 0.12030, 0.02000)]),  # noqa: E501
        ("power_Delta0_disc4pct_hetero", False, [(0.01, 0.005, 0.005), (0.03, 0.015, 0.015), (0.08, 0.040, 0.040)]),  # noqa: E501
        ("power_Delta0_disc6pct_hetero", False, [(0.01, 0.005, 0.005), (0.03, 0.025, 0.025), (0.09, 0.060, 0.060)]),  # noqa: E501
    ]
    c3_cases = [
        ("null_homogeneous_sparse_disc1.5pct", True, [(0.002, 0.0125, 0.0025)] * 3),
        ("null_ultra_sparse_p01_zero_hom", True, [(0.000, 0.0100, 0.0000)] * 3),
        ("null_low_concentrated_0_0.5_4pct", True, [(0.000, 0.000, 0.000), (0.001, 0.0035, 0.0015), (0.005, 0.03406, 0.00600)]),  # noqa: E501
        ("null_extreme_low_only_0_0_3pct_p01_0", True, [(0.000, 0.000, 0.000), (0.000, 0.000, 0.000), (0.005, 0.030075, 0.0000)]),  # noqa: E501
        ("null_opposing_m0.5_0_p3.5pct", True, [(0.002, 0.001, 0.006), (0.003, 0.002, 0.002), (0.010, 0.03812, 0.00300)]),  # noqa: E501
        ("power_Delta0_disc0.8pct_hetero", False, [(0.000, 0.0005, 0.0005), (0.002, 0.003, 0.003), (0.006, 0.0085, 0.0085)]),  # noqa: E501
        ("power_Delta0_disc1.2pct_hetero", False, [(0.001, 0.0008, 0.0008), (0.003, 0.004, 0.004), (0.008, 0.0132, 0.0132)]),  # noqa: E501
    ]
    c1_c3_stress: dict[str, dict[str, Any]] = {"C1_composite_d0_2pct": {}, "C3_serial_d0_1pct": {}}
    for grp_key, d0, case_list in [
        ("C1_composite_d0_2pct", 0.02, c1_cases),
        ("C3_serial_d0_1pct", 0.010, c3_cases),
    ]:
        for cname, is_null, s_probs in case_list:
            n10_g = np.zeros((M_stress, 3))
            n01_g = np.zeros((M_stress, 3))
            for g, (n_s, (p11, p10, p01)) in enumerate(zip(TIER_B_STRATA_N, s_probs, strict=True)):
                dr = rng.multinomial(
                    int(n_s), [p11, p10, p01, 1.0 - p11 - p10 - p01], size=M_stress
                )
                n10_g[:, g] = dr[:, 1]
                n01_g[:, g] = dr[:, 2]
            pvals, _ = stratified_maxsafe_tango_logp_and_p(n10_g, n01_g, TIER_B_STRATA_N, d0=d0)
            rej = float(np.mean(pvals <= alpha_step1))
            if is_null:
                assert rej <= alpha_step1 + 3.0 * mcse_stress, f"{grp_key} {cname} exceeded: {rej}"
            else:
                assert rej >= 0.84, f"{grp_key} {cname} underpowered: {rej}"
            c1_c3_stress[grp_key][cname] = {
                "rejection_rate_pct": round(rej * 100.0, 3),
                "is_boundary_null": is_null,
            }

    n_okbp, m_okbp = 150, 5000
    case_disc_c1 = np.linspace(0.005, 0.075, n_okbp)
    case_disc_c3 = np.linspace(0.000, 0.016, n_okbp)

    def sim_openkbp_proxy_2stage(
        p10_c: NDArray[np.float64], p01_c: NDArray[np.float64], d0: float
    ) -> float:
        idx = rng.integers(0, n_okbp, size=(m_okbp, v_tot))
        u = rng.random(size=(m_okbp, v_tot))
        n10 = np.sum(u < p10_c[idx], axis=1, keepdims=True)
        n01 = np.sum((u >= p10_c[idx]) & (u < p10_c[idx] + p01_c[idx]), axis=1, keepdims=True)
        pvals, _ = stratified_maxsafe_tango_logp_and_p(n10, n01, np.array([v_tot]), d0=d0)
        return float(np.mean(pvals <= alpha_step1)) * 100.0

    okbp_c1_pow = sim_openkbp_proxy_2stage(case_disc_c1 / 2.0, case_disc_c1 / 2.0, d0=0.02)
    p10_c1_null = np.clip(case_disc_c1 / 2.0 + 0.01, 0.0, 0.9)
    p01_c1_null = np.clip(case_disc_c1 / 2.0 - 0.01, 0.0, 0.9)
    p10_c1_null += 0.02 - float(np.mean(p10_c1_null - p01_c1_null))
    okbp_c1_null = sim_openkbp_proxy_2stage(p10_c1_null, p01_c1_null, d0=0.02)
    okbp_c3_pow = sim_openkbp_proxy_2stage(case_disc_c3 / 2.0, case_disc_c3 / 2.0, d0=0.010)
    okbp_c3_null = sim_openkbp_proxy_2stage(
        np.linspace(0.002, 0.022, n_okbp), np.full(n_okbp, 0.002), d0=0.010
    )
    assert okbp_c1_pow >= 94.0 and okbp_c1_null <= 1.0
    assert okbp_c3_pow >= 93.0 and okbp_c3_null <= 1.0

    openkbp_proxy_oc = {
        "classification": "SYNTHETIC_OPENKBP_SAMPLING_DESIGN_PROXY_NOT_RAW_OPENKBP_DATA",
        "illustrative_pool_size": n_okbp,
        "M_two_stage_reps": m_okbp,
        "C1_composite_power_Delta0_mean_disc4pct": round(okbp_c1_pow, 2),
        "C1_composite_boundary_null_Delta_plus2pct": round(okbp_c1_null, 3),
        "C3_serial_power_Delta0_mean_disc0.8pct": round(okbp_c3_pow, 2),
        "C3_serial_boundary_null_Delta_plus1pct": round(okbp_c3_null, 3),
    }

    dr1 = rng.multinomial(v_tot, [0.03, 0.03, 0.01, 0.93], size=M_iut)
    p_s1, _ = stratified_maxsafe_tango_logp_and_p(
        dr1[:, 1:2], dr1[:, 2:3], np.array([v_tot]), d0=0.02
    )
    n10_s2 = np.zeros((M_iut, 3))
    n01_s2 = np.zeros((M_iut, 3))
    s2_probs = [(0.002, 0.001, 0.006), (0.003, 0.002, 0.002), (0.010, 0.03812, 0.00300)]
    for g, (n_s, (p11, p10, p01)) in enumerate(zip(TIER_B_STRATA_N, s2_probs, strict=True)):
        dr = rng.multinomial(int(n_s), [p11, p10, p01, 1.0 - p11 - p10 - p01], size=M_iut)
        n10_s2[:, g] = dr[:, 1]
        n01_s2[:, g] = dr[:, 2]
    p_s2_raw, _ = stratified_maxsafe_tango_logp_and_p(n10_s2, n01_s2, TIER_B_STRATA_N, d0=0.010)
    veto_s2 = ((np.sum(n10_s2, axis=1) - np.sum(n01_s2, axis=1)) / v_tot > 0.005).astype(
        np.float64
    )
    p_s2 = np.maximum(p_s2_raw, veto_s2)
    k_s3 = rng.binomial(v_tot, 0.12, size=M_iut)
    p_s3_raw = np.asarray(stats.binom.cdf(k_s3, v_tot, 0.12), dtype=np.float64)
    p_s3 = np.maximum(p_s3_raw, (k_s3 / v_tot > 0.10).astype(np.float64))
    k_s4 = rng.binomial(v_tot, 0.015, size=M_iut)
    p_s4_raw = np.asarray(stats.binom.cdf(k_s4, v_tot, 0.015), dtype=np.float64)
    p_s4 = np.maximum(p_s4_raw, (k_s4 / v_tot > 0.010).astype(np.float64))

    p_mat_veto = np.column_stack([p_s1, p_s2, p_s3, p_s4])
    p_mat_raw = np.column_stack([p_s1, p_s2_raw, p_s3_raw, p_s4_raw])
    fwer_veto = float(np.mean(np.min(p_mat_veto, axis=1) <= alpha_step1)) * 100.0
    fwer_no_veto = float(np.mean(np.min(p_mat_raw, axis=1) <= alpha_step1)) * 100.0
    g_mask = np.array([True, True, True, True], dtype=bool)
    holm_g_veto = sequential_holm_fwer(p_mat_veto, 0.025, g_mask) * 100.0
    holm_g_raw = sequential_holm_fwer(p_mat_raw, 0.025, g_mask) * 100.0
    # Mixed null: sites 0,1 true null; sites 2,3 alternative with strong signal.
    m_mask = np.array([True, True, False, False], dtype=bool)
    p_mix_veto = np.column_stack([p_s1, p_s2, rng.uniform(0.0, 1e-4, M_iut), rng.uniform(0.0, 1e-4, M_iut)])  # noqa: E501
    p_mix_raw = np.column_stack([p_s1, p_s2_raw, rng.uniform(0.0, 1e-4, M_iut), rng.uniform(0.0, 1e-4, M_iut)])  # noqa: E501
    holm_m_veto = sequential_holm_fwer(p_mix_veto, 0.025, m_mask) * 100.0
    holm_m_raw = sequential_holm_fwer(p_mix_raw, 0.025, m_mask) * 100.0
    assert max(fwer_veto, fwer_no_veto, holm_g_veto, holm_g_raw, holm_m_veto, holm_m_raw) <= 2.5

    return {
        "site_level_iut_holm_procedure": {
            "holm_alpha_FWER_pct": 2.5, "site_specific_safety_claims_permitted": True,
            "adversarial_4site_mixed_null_M": M_iut,
            "four_site_bonferroni_fwer_check": {"with_veto_pct": round(fwer_veto, 3), "pure_pvals_pct": round(fwer_no_veto, 3)},  # noqa: E501
            "four_site_holm_global_null_fwer_check": {"with_veto_pct": round(holm_g_veto, 3), "pure_pvals_pct": round(holm_g_raw, 3)},  # noqa: E501
            "four_site_holm_mixed_null_fwer_check": {"with_veto_pct": round(holm_m_veto, 3), "pure_pvals_pct": round(holm_m_raw, 3)},  # noqa: E501
            "adversarial_4site_mixed_null_FWER_with_veto_pct": round(fwer_veto, 3),
            "adversarial_4site_mixed_null_FWER_pure_pvals_pct": round(fwer_no_veto, 3),
        },
        "hoeffding_conservative_absolute_caps_corroboration": hoeffding_audit,
        "tier_b_maxsafe_tango_asymptotic_stress_C1_and_C3": c1_c3_stress,
        "hnscc_openkbp_synthetic_sampling_design_proxy_oc": openkbp_proxy_oc,
    }
