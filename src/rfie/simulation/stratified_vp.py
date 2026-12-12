"""RFIE Protocol v3.4.9a — Stratified Virtual-Patient Smoke Test & H4 Re-exports."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda
from rfie.simulation.h4_oc_suite import (
    LN10,
    TIER_B_STRATA_N,
    compute_site_iut_pvalue,
    exact_poisson_binomial_cdf,
    run_complete_h4_oc_suite,
    stratified_maxsafe_tango_logp_and_p,
)

__all__ = [
    "LN10",
    "TIER_B_STRATA_N",
    "compute_site_iut_pvalue",
    "exact_poisson_binomial_cdf",
    "run_complete_h4_oc_suite",
    "run_hierarchical_coupled_vp_smoke_test",
    "stratified_maxsafe_tango_logp_and_p",
]


def run_hierarchical_coupled_vp_smoke_test(
    tier_b_archetypes: dict[str, dict[str, dict[str, Any]]],
    prostate_registry_specs: Sequence[dict[str, Any]],
    sample_outer_fn: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64]]],
    map_outer_fn: Callable[..., dict[str, dict[str, Any]]],
    sample_inner_fn: Callable[
        ...,
        tuple[
            dict[str, dict[str, NDArray[np.float64]]],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
    ],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run two-level hierarchical coupled 2,000-VP smoke test for Prostate Tier B."""
    v_tot = int(np.sum(TIER_B_STRATA_N))
    stratum_labels = (
        ["High_Sparing"] * int(TIER_B_STRATA_N[0])
        + ["Moderate_Sparing"] * int(TIER_B_STRATA_N[1])
        + ["Low_Sparing"] * int(TIER_B_STRATA_N[2])
    )
    organ_specs = [dict(sp, tb_key=f"PROSTATE_{sp['organ_id']}") for sp in prostate_registry_specs]
    s_mats = {
        sp["name"]: np.array(
            [tier_b_archetypes[sp["tb_key"]][st]["s_Ok"] for st in stratum_labels],
            dtype=np.float64,
        )
        for sp in organ_specs
    }
    inner_re, _, _ = sample_inner_fn(
        v_tot, organ_specs, rho_pat=0.50, sigma_pat=0.08, sigma_logit=0.40, rng=rng
    )
    c_proxy = np.clip(rng.normal(0.995, 0.015, size=v_tot), 0.95, 1.04)

    def eval_cohort(
        pop_params: dict[str, dict[str, Any]], scale_vec: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        breach = np.zeros(v_tot, dtype=bool)
        for sp in organ_specs:
            nm = sp["name"]
            s_t = torch.tensor(s_mats[nm], dtype=torch.float64)
            v_t = torch.full_like(s_t, 1.0 / float(s_t.shape[1]))
            d_t = torch.tensor(78.0 * scale_vec, dtype=torch.float64).unsqueeze(-1)
            q_t = torch.tensor(39.0 * (2.0 * scale_vec) ** 2, dtype=torch.float64)
            td50_t = torch.tensor(
                pop_params[nm]["TD50_pop"] * inner_re[nm]["td50_mult"], dtype=torch.float64
            )
            ntcp_t, _, _ = eval_lkb_from_qeff_cuda(
                d_t, q_t, s_t, v_t, td50_t,
                float(pop_params[nm]["m_pop"]), float(pop_params[nm]["n_pop"]), float(sp["rho_O"]),
            )
            breach |= ntcp_t.numpy() > sp["tau"]
        return breach

    def summarize_iut(
        pop_params: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        bs_all = eval_cohort(pop_params, np.ones(v_tot))
        bp_all = eval_cohort(pop_params, c_proxy)
        n10_g: list[int] = []
        n01_g: list[int] = []
        idx0 = 0
        s_rates: dict[str, Any] = {}
        strata_names = ["High_Sparing", "Moderate_Sparing", "Low_Sparing"]
        for sname, n_s in zip(strata_names, TIER_B_STRATA_N, strict=True):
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
        _, lp_c1 = stratified_maxsafe_tango_logp_and_p(
            np.array([n10_g]), np.array([n01_g]), TIER_B_STRATA_N, d0=0.02
        )
        iut = compute_site_iut_pvalue(float(lp_c1[0]), int(np.sum(bp_all)), v_tot)
        return s_rates, iut, float(np.mean(bs_all))

    mle_pop = {
        sp["name"]: {"TD50_pop": sp["TD50"], "m_pop": sp["m"], "n_pop": sp["n"]}
        for sp in organ_specs
    }
    stratum_rates, mle_iut, _ = summarize_iut(mle_pop)
    assert (
        stratum_rates["Low_Sparing"]["static_breach_rate"]
        > stratum_rates["High_Sparing"]["static_breach_rate"]
    )
    assert mle_iut["log10_p_iut"] < -2.0

    r_smoke = 10
    z_out, _ = sample_outer_fn(r_smoke, len(organ_specs), -0.3, 0.50, 0.30, rng)
    out_mapped = map_outer_fn(z_out, organ_specs)
    outer_static_rates: list[float] = []
    outer_iut_log10p: list[float] = []
    outer_clear_step1 = 0
    for r in range(r_smoke):
        pop_r = {
            sp["name"]: {
                "TD50_pop": float(out_mapped[sp["name"]]["TD50_pop"][r]),
                "m_pop": float(out_mapped[sp["name"]]["m_pop"][r]),
                "n_pop": float(out_mapped[sp["name"]]["n_pop"][r]),
            }
            for sp in organ_specs
        }
        _, iut_r, sr_r = summarize_iut(pop_r)
        outer_static_rates.append(sr_r)
        outer_iut_log10p.append(float(iut_r["log10_p_iut"]))
        if float(iut_r["log10_p_iut"]) <= float(np.log10(0.00625)):
            outer_clear_step1 += 1

    return {
        "classification": (
            "COUPLED_2000_VP_HIERARCHICAL_SMOKE_TEST_RANDOM_DOSE_PROXY_NOT_MPC_VALIDATION"
        ),
        "site_demo": (
            "PROSTATE_TierB_TwoLevel_Hierarchical_SmokeTest "
            "(M_s empty: serial components omitted)"
        ),
        "V_total": v_tot,
        "level1_outer_smoke_reps": r_smoke,
        "planned_phase4_outer_sensitivity_reps": 50,
        "mle_stratum_realized_rates": stratum_rates,
        "mle_site_level_IUT": mle_iut,
        "outer_smoke_static_breach_rate_range": [
            round(min(outer_static_rates), 4),
            round(max(outer_static_rates), 4),
        ],
        "outer_smoke_iut_log10p_range_display": [
            round(min(outer_iut_log10p), 4),
            round(max(outer_iut_log10p), 4),
        ],
        "unrounded_log10p_used_for_all_decisions": True,
        "outer_smoke_clear_at_alpha00625_count": f"{outer_clear_step1}/{r_smoke}",
    }
