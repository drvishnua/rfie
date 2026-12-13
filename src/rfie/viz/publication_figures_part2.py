"""Publication-ready Phase 4B and Phase 5 figures (Okabe-Ito, 300 dpi PNG + SVG)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

_OKABE_ITO: tuple[str, ...] = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"
)
_CFG_ORDER: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_P4B_ORDER: tuple[str, ...] = (
    "1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE",
    "4_GBM", "1B_HNSCC_Hybrid", "2B_NSCLC_Huang_CRT",
)
_SHORT: dict[str, str] = {
    "1A_HNSCC_Pure": "1A HNSCC", "1B_HNSCC_Hybrid": "1B Hybrid",
    "2A_NSCLC_Belderbos_RT": "2A Belderbos", "2B_NSCLC_Huang_CRT": "2B Huang",
    "3_PROSTATE": "3 Prostate", "4_GBM": "4 GBM",
}


def _add_primary_expl_divider(ax: Any, x_split: float = 3.5) -> None:
    ax.axvline(x_split, color="#555555", ls="--", lw=1.0, alpha=0.8)
    ax.text(
        0.33, 1.02, "Primary (Confirmatory)", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7.5, color="#333333", fontweight="bold",
    )
    ax.text(
        0.83, 1.02, "Exploratory", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7.5, color="#555555", fontweight="bold",
    )


def fig4_phase4b(
    out_dir: Path,
    p4b: dict[str, Any],
    r50: dict[str, Any],
    save_fn: Callable[[Figure, Path, str], list[str]],
) -> list[str]:
    """Render 2x2 Phase 4B H4 Adaptive MPC safety, IUT, efficacy, and R=50 figure."""
    sites = p4b["sites"]
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=True)
    cids = [c for c in _P4B_ORDER if c in sites]
    x = np.arange(len(cids))
    labels = [_SHORT[c] for c in cids]

    # Panel A: Composite Toxicity
    p_std = [float(sites[c]["hat_p_comp_std"]) for c in cids]
    p_mpc = [float(sites[c]["hat_p_comp_mpc"]) for c in cids]
    ax1.bar(x - 0.18, p_std, width=0.35, color=_OKABE_ITO[3], label="S_std")
    ax1.bar(x + 0.18, p_mpc, width=0.35, color=_OKABE_ITO[2], label="Causal MPC")
    ax1.axhline(0.10, color="#000000", ls=":", lw=1.2, label="Veto (10%)")
    ax1.set_xticks(x, labels, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Composite Toxicity Rate")
    ax1.set_title("A. H4 Composite Toxicity (S_std vs Causal MPC)", fontsize=10, fontweight="bold", pad=16)  # noqa: E501
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)
    _add_primary_expl_divider(ax1)

    # Panel B: Unrounded log10(p_s^IUT)
    lp_iut = [float(sites[c]["iut"]["log10_p_iut"]) for c in cids]
    holm1 = float(np.log10(0.00625))
    ax2.bar(x, lp_iut, color=_OKABE_ITO[0], alpha=0.88)
    ax2.axhline(holm1, color="#D55E00", ls="--", lw=1.3, label=f"Holm Step 1 ({holm1:.3f})")
    ax2.set_xticks(x, labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("log10(p_s^IUT)")
    ax2.set_ylim(min(lp_iut) * 1.15, 1.3)
    ax2.set_title("B. Unrounded log10(p_s^IUT) vs Holm Step 1", fontsize=10, fontweight="bold", pad=16)  # noqa: E501
    for xi, val, c in zip(x, lp_iut, cids, strict=True):
        if c == "2B_NSCLC_Huang_CRT" and abs(val) < 1e-9:
            ax2.text(xi, 0.25, "0.0 (veto)", ha="center", va="bottom", fontsize=7.5, color="#D55E00", fontweight="bold")  # noqa: E501
        else:
            ax2.text(xi, val - 0.3, f"{val:.2f}", ha="center", va="top", fontsize=7.5, color="#111111")  # noqa: E501
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(axis="y", alpha=0.25)
    _add_primary_expl_divider(ax2)

    # Panel C: Paired Efficacy Median Delta P+_indep (MPC vs S_std)
    med_dp = [float(sites[c].get("median_delta_p_plus_vs_std", 0.0)) for c in cids]
    eff_map = p4b.get("holm", {}).get("efficacy_confirmed_by_site", {})
    eff_pass = [bool(eff_map.get(c, False)) for c in cids]
    bar_colors = [
        _OKABE_ITO[2] if ep else ("#999999" if c in ("1B_HNSCC_Hybrid", "2B_NSCLC_Huang_CRT") else _OKABE_ITO[5])  # noqa: E501
        for c, ep in zip(cids, eff_pass, strict=True)
    ]
    ax3.bar(x, med_dp, color=bar_colors, alpha=0.9)
    ax3.axhline(0.0, color="#333333", lw=0.9)
    ax3.set_xticks(x, labels, rotation=20, ha="right", fontsize=8.5)
    ax3.set_ylabel("Median ΔP+_indep (MPC - S_std)")
    ax3.set_ylim(min(min(med_dp), 0.0) - 0.02, max(med_dp) + 0.035)
    ax3.set_title("C. Paired Efficacy Median ΔP+_indep (MPC vs S_std)", fontsize=10, fontweight="bold", pad=16)  # noqa: E501
    for xi, val, c, ep in zip(x, med_dp, cids, eff_pass, strict=True):
        tag = f"+{val:.4f} *" if ep else (
            "Safety-only" if sites[c].get("safety_only") else (
                "Expl." if c in ("1B_HNSCC_Hybrid", "2B_NSCLC_Huang_CRT") else f"{val:+.4f} n.s."
            )
        )
        va = "bottom" if val >= 0 else "top"
        y_off = 0.003 if val >= 0 else -0.003
        ax3.text(xi, val + y_off, tag, ha="center", va=va, fontsize=7.5, fontweight="bold" if ep else "normal")  # noqa: E501
    ax3.grid(axis="y", alpha=0.25)
    _add_primary_expl_divider(ax3)

    # Panel D: Secondary R=50 Outer Pass Fraction
    r50_pass = [float(r50[c]["iut_pass_frac"]) for c in cids]
    ax4.bar(x, r50_pass, color=_OKABE_ITO[4], alpha=0.88)
    ax4.set_xticks(x, labels, rotation=20, ha="right", fontsize=8.5)
    ax4.set_ylim(0.0, 1.12)
    ax4.set_ylabel("Outer Pass Fraction (R = 50)")
    ax4.set_title("D. Secondary R=50 Outer Sensitivity Pass Fraction", fontsize=10, fontweight="bold", pad=16)  # noqa: E501
    for xi, val in zip(x, r50_pass, strict=True):
        ax4.text(xi, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax4.grid(axis="y", alpha=0.25)
    _add_primary_expl_divider(ax4)

    fig.suptitle("Phase 4B H4 Causal Adaptive MPC: Confirmatory Safety, Efficacy & Sensitivity", fontsize=12, fontweight="bold")  # noqa: E501
    return save_fn(fig, out_dir, "fig4_phase4b_h4_adaptive_mpc")


def fig5_phase5(
    out_dir: Path,
    gs: dict[str, Any],
    nl: dict[str, Any],
    geo: dict[str, Any],
    save_fn: Callable[[Figure, Path, str], list[str]],
) -> list[str]:
    """Render 2x2 Phase 5 global sensitivity, Level 2 grid, LQL, and geometry figure."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)

    # Panel A: 4x10 Heatmap of Joint Tumour+OAR Sobol Total-Order S_Ti across 4 primary sites
    use_joint = any("sobol_joint_tumour_plus_oar" in gs["sites"][c] for c in gs["sites"])
    pnames = list(gs.get("joint_parameters", gs["parameters"]) if use_joint else gs["parameters"])
    gs_sites = [c for c in ("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM") if c in gs["sites"]]  # noqa: E501
    s_key = "sobol_joint_tumour_plus_oar" if use_joint else "sobol_delta_p_plus"
    s_mat = np.array([
        [float(v) for v in gs["sites"][c][s_key]["S_Ti"]] for c in gs_sites
    ])
    im1 = ax1.imshow(s_mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(1.0, float(np.max(s_mat))))  # noqa: E501
    ax1.set_xticks(range(len(pnames)), pnames, rotation=25, ha="right", fontsize=8)
    ax1.set_yticks(range(len(gs_sites)), [_SHORT[c] for c in gs_sites], fontsize=8.5)
    ax1.set_title("A. Joint Tumour+OAR Sobol S_Ti Across 4 Primary Sites" if use_joint else "A. Sobol Total-Order Sensitivity (S_Ti) Across 4 Primary Sites", fontsize=10, fontweight="bold")  # noqa: E501
    for i in range(s_mat.shape[0]):
        for j in range(s_mat.shape[1]):
            val = s_mat[i, j]
            ax1.text(
                j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if val > 0.55 else "#111111",
            )
    fig.colorbar(im1, ax=ax1, label="S_Ti", shrink=0.85)

    # Panel B: Level 2 Prostate NTCP Grid (sigma_logit = 0.40) across rho_pat
    l2 = nl["level2_heterogeneity_grid"]
    sub_l2 = [r for r in l2 if r["sigma_logit"] == 0.4]
    sp_vals = sorted({r["sigma_pat"] for r in sub_l2})
    rp_vals = sorted({r["rho_pat"] for r in sub_l2})
    mat = np.array([
        [next(r["prostate_mean_comp_ntcp"] for r in sub_l2 if r["sigma_pat"] == a and r["rho_pat"] == b)  # noqa: E501
         for b in rp_vals] for a in sp_vals
    ])
    im2 = ax2.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(rp_vals)), [f"{v:.2f}" for v in rp_vals])
    ax2.set_yticks(range(len(sp_vals)), [f"{v:.2f}" for v in sp_vals])
    ax2.set_xlabel("rho_pat (Inter-Organ Correlation)")
    ax2.set_ylabel("sigma_pat (Patient Frailty SD)")
    ax2.set_title("B. Level 2 Prostate NTCP (sigma_logit = 0.40)\n(LKB-only Prostate OARs; sigma_logit invariant)", fontsize=9.5, fontweight="bold")  # noqa: E501
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = float(mat[i, j])
            ax2.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8,
                     color="white" if v > 0.038 else "#111111", fontweight="bold" if v > 0.038 else "normal")  # noqa: E501
    fig.colorbar(im2, ax=ax2, label="Mean Composite NTCP", shrink=0.85)

    # Panel C: LQL vs LQ Max |Delta NTCP| (LKB-only) by Dose Domain
    lql = nl["lql_high_dose_oar_audit"]
    pri_d = [float((lql.get(c, {}).get("primary_le_8Gy") or {}).get("max_abs_delta_ntcp_lkb_only") or (lql.get(c, {}).get("primary_le_8Gy") or {}).get("max_abs_delta_ntcp") or 0.0) for c in _CFG_ORDER]  # noqa: E501
    exp_d = [float((lql.get(c, {}).get("exploratory_gt_8Gy") or {}).get("max_abs_delta_ntcp_lkb_only") or (lql.get(c, {}).get("exploratory_gt_8Gy") or {}).get("max_abs_delta_ntcp") or 0.0) for c in _CFG_ORDER]  # noqa: E501
    xc = np.arange(len(_CFG_ORDER))
    ax3.bar(xc - 0.18, pri_d, width=0.35, color=_OKABE_ITO[2], label="Primary <=8 Gy/fx")
    ax3.bar(xc + 0.18, exp_d, width=0.35, color=_OKABE_ITO[3], label="Exploratory >8 Gy/fx")
    ax3.set_xticks(xc, [_SHORT[c] for c in _CFG_ORDER], rotation=20, ha="right", fontsize=8.5)
    ax3.set_ylabel("Max |ΔNTCP| (LQL vs LQ)")
    ax3.set_title("C. LQL High-Dose OAR Audit (LKB OARs Only; Logistic N/A)", fontsize=9.6, fontweight="bold")  # noqa: E501
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.25)

    # Panel D: Geometry Sensitivity Cap Feasibility P(all NTCP <= tau_O) across all 5 cohorts
    indep = geo["independent_tier_b"]
    geo_cohorts: list[tuple[str, dict[str, Any]]] = [
        (_SHORT[c], indep[c]["roles"]) for c in indep
    ]
    if "openkbp_n167_3oar" in geo:
        geo_cohorts.append(("1A OpenKBP (N=167)", geo["openkbp_n167_3oar"]["roles"]))
    xi = np.arange(len(geo_cohorts))
    f_std = [float(r["S_std"]["feasible_frac"]) for _, r in geo_cohorts]
    f_h1b = [float(r["h1b_champion"]["feasible_frac"]) for _, r in geo_cohorts]
    f_h1a = [float(r["best_h1a"]["feasible_frac"]) for _, r in geo_cohorts]
    b1 = ax4.bar(xi - 0.25, f_std, width=0.24, color=_OKABE_ITO[7], label="S_std")
    b2 = ax4.bar(xi, f_h1b, width=0.24, color=_OKABE_ITO[3], label="Locked h1b_champion")
    b3 = ax4.bar(xi + 0.25, f_h1a, width=0.24, color=_OKABE_ITO[0], label="Locked best_h1a")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)  # noqa: E501
    ax4.set_xticks(xi, [lbl for lbl, _ in geo_cohorts], rotation=18, ha="right", fontsize=8)
    ax4.set_ylim(0.0, 1.16)
    ax4.set_ylabel("Cap Feasibility P(all NTCP <= tau_O)")
    ax4.set_title("D. Geometry Sensitivity Cap Feasibility (Indep. Tier B + N=167 Overlapping OpenKBP)", fontsize=9.0, fontweight="bold")  # noqa: E501
    ax4.legend(fontsize=7.5, loc="upper right")
    ax4.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 5 Global Sensitivity, Two-Level NTCP, LQL Audit & Geometry Suite", fontsize=12, fontweight="bold")  # noqa: E501
    return save_fn(fig, out_dir, "fig5_phase5_sensitivity_suite")
