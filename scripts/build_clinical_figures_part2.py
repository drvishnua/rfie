"""Clinician-first Figures 4 & 5 and Supplementary S1-S4 copies for Green Journal."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from rfie.config import REPO_ROOT

_OKABE_ITO: tuple[str, ...] = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"
)
_P4B_ORDER: tuple[str, ...] = (
    "1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE",
    "4_GBM", "1B_HNSCC_Hybrid", "2B_NSCLC_Huang_CRT",
)
_CLIN_SHORT: dict[str, str] = {
    "1A_HNSCC_Pure": "HNSCC\n(Std OARs)",
    "1B_HNSCC_Hybrid": "HNSCC\n(+Dysphagia)",
    "2A_NSCLC_Belderbos_RT": "NSCLC\n(RT-Alone)",
    "2B_NSCLC_Huang_CRT": "NSCLC\n(Conc CRT)",
    "3_PROSTATE": "Prostate\n(Localized)",
    "4_GBM": "GBM\n(Primary)",
}


def fig4_open_loop_vs_adaptive(
    out_dir: Path, save_fn: Callable[[Figure, Path, str], list[str]]
) -> list[str]:
    """Render 2x2 clinical outcome dashboard: Open-Loop vs Weekly Adaptive RT."""
    setb = json.loads((REPO_ROOT / "results" / "phase4" / "phase4a_h1b_h1a_setB_results.json").read_text(encoding="utf-8"))  # noqa: E501
    p4b = json.loads((REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json").read_text(encoding="utf-8"))  # noqa: E501
    sites = p4b["sites"]
    cids = list(_P4B_ORDER)
    x = np.arange(len(cids))
    labels = [_CLIN_SHORT[c] for c in cids]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=True)

    # Panel A: Open-Loop E[Delta P+_indep] & Posterior Dominance
    ol_keys = ["2B_NSCLC_Huang_CRT__Moderate_Sparing" if c == "2B_NSCLC_Huang_CRT" else c for c in cids]  # noqa: E501
    dp_ol = [float(setb[k]["e_setB_delta_p_plus"]) for k in ol_keys]
    dom_ol = [100.0 * float(setb[k]["p_setB_h1a_union"]) for k in ol_keys]
    bars_a = ax1.bar(x, dp_ol, color=[_OKABE_ITO[2] if d >= 95.0 else _OKABE_ITO[5] for d in dom_ol], alpha=0.9)  # noqa: E501
    ax1.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax1.set_xticks(x, labels, fontsize=8)
    ax1.set_ylim(0.0, max(dp_ol) * 1.24)
    ax1.set_ylabel("Expected Composite Index Gain (ΔP+_indep)")
    ax1.set_title("A. Open-Loop Non-Uniform vs Standard Uniform RT", fontsize=10, fontweight="bold")
    for b, dom in zip(bars_a, dom_ol, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.012, f"{dom:.1f}%\npost.", ha="center", va="bottom", fontsize=7.2)  # noqa: E501
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Weekly Adaptive Composite Toxicity (%) vs Standard
    p_std = [100.0 * float(sites[c]["hat_p_comp_std"]) for c in cids]
    p_mpc = [100.0 * float(sites[c]["hat_p_comp_mpc"]) for c in cids]
    ax2.bar(x - 0.18, p_std, width=0.35, color="#888888", label="Standard Uniform RT")
    ax2.bar(x + 0.18, p_mpc, width=0.35, color=_OKABE_ITO[0], label="Weekly Adaptive RT")
    ax2.axhline(10.0, color=_OKABE_ITO[3], ls="--", lw=1.3, label="10% Safety Cap")
    ax2.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax2.set_xticks(x, labels, fontsize=8)
    ax2.set_ylabel("Simulated Composite Toxicity (%)")
    ax2.set_title("B. Weekly Adaptive Composite Toxicity vs 10% Cap", fontsize=10, fontweight="bold")  # noqa: E501
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Paired Adaptive Delta P+_indep
    med_dp = [float(sites[c]["median_delta_p_plus_vs_std"]) for c in cids]
    eff = p4b["holm"]["efficacy_confirmed_by_site"]
    c_bars = [_OKABE_ITO[2] if eff.get(c, False) else _OKABE_ITO[3] if sites[c]["iut_components"]["i_veto"] else "#999999" for c in cids]  # noqa: E501
    bars_c = ax3.bar(x, med_dp, color=c_bars, alpha=0.9)
    ax3.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax3.set_xticks(x, labels, fontsize=8)
    ax3.set_ylim(0.0, max(med_dp) * 1.25)
    ax3.set_ylabel("Median Paired ΔP+_indep (Adaptive - Std)")
    ax3.set_title("C. Weekly Adaptive Composite Index Gain", fontsize=10, fontweight="bold")
    for b, c, val in zip(bars_c, cids, med_dp, strict=True):
        lbl = f"+{val:.3f}*" if eff.get(c, False) else ("Vetoed (>10%)" if sites[c]["iut_components"]["i_veto"] else "Safety-only")  # noqa: E501
        ax3.text(b.get_x() + b.get_width() / 2.0, val + 0.005, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold" if eff.get(c, False) else "normal")  # noqa: E501
    ax3.grid(axis="y", alpha=0.25)

    # Panel D: Clinical Adaptation Actions Used (Stacked Horizontal)
    groups = [
        ("Standard Cadence", ("STD_0.80", "STD_0.90", "STD_1.00", "STD_1.10"), _OKABE_ITO[0]),
        ("Accelerated", ("ACCEL_0.90", "ACCEL_1.00", "ACCEL_1.10"), _OKABE_ITO[2]),
        ("Break / Hypo", ("BREAK_0.85", "BREAK_1.00", "BREAK_1.10", "HYPO_FEWER_FX", "EARLY_STOP"), _OKABE_ITO[1]),  # noqa: E501
    ]
    y = np.arange(len(cids))
    left = np.zeros(len(cids))
    for g_name, keys, col in groups:
        vals = []
        for c in cids:
            tad = sites[c]["temporal_action_distribution"]
            tot = max(sum(tad.values()), 1)
            vals.append(100.0 * sum(tad.get(k, 0) for k in keys) / tot)
        arr = np.asarray(vals)
        ax4.barh(y, arr, left=left, color=col, alpha=0.9, label=g_name)
        left += arr
    ax4.set_yticks(y, [lbl.replace("\n", " ") for lbl in labels], fontsize=8)
    ax4.set_xlim(0.0, 100.0)
    ax4.set_xlabel("Share of Weekly Adaptation Decisions (%)")
    ax4.set_title("D. Clinical Adaptation Cadence Selection", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=7.8, loc="lower right")
    ax4.grid(axis="x", alpha=0.25)

    fig.suptitle("Open-Loop vs Weekly Biologically Adaptive Radiotherapy Outcomes", fontsize=12, fontweight="bold")  # noqa: E501
    return save_fn(fig, out_dir, "fig4_open_loop_vs_adaptive_clinical_outcomes")


def fig5_7r_sensitivity_and_guardrails(
    out_dir: Path, save_fn: Callable[[Figure, Path, str], list[str]]
) -> list[str]:
    """Render 2x2 7R sensitivity heatmap, LQL guardrail, N=167 geometry, and rho_event."""
    gs = json.loads((REPO_ROOT / "results" / "phase5" / "phase5_global_sensitivity.json").read_text(encoding="utf-8"))  # noqa: E501
    nl = json.loads((REPO_ROOT / "results" / "phase5" / "phase5_ntcp_lql_w95_5.json").read_text(encoding="utf-8"))  # noqa: E501
    geo = json.loads((REPO_ROOT / "results" / "phase5" / "phase5_geometry_sensitivity.json").read_text(encoding="utf-8"))  # noqa: E501
    p4b = json.loads((REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json").read_text(encoding="utf-8"))  # noqa: E501

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.0, 9.4), constrained_layout=True)

    # Panel A: 4x10 Joint Tumour+OAR Sobol S_Ti Heatmap with clinician labels
    p_lbls = [
        r"Intrinsic $\alpha$", r"Frac. $\beta$", r"Tum. $T_{1/2}$", r"Repop. $T_k$", "Repop. Rate",
        "Hypoxic Frac.", "OER", r"Clon. $\rho$", r"OAR $TD_{50}$", r"OAR $T_{1/2}$",
    ]
    gs_sites = ["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"]
    s_mat = np.array([gs["sites"][c]["sobol_joint_tumour_plus_oar"]["S_Ti"] for c in gs_sites], dtype=float)  # noqa: E501
    im1 = ax1.imshow(s_mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(1.0, float(np.max(s_mat))))  # noqa: E501
    ax1.set_xticks(range(len(p_lbls)), p_lbls, rotation=28, ha="right", fontsize=7.5)
    ax1.set_yticks(range(len(gs_sites)), [_CLIN_SHORT[c].replace("\n", " ") for c in gs_sites], fontsize=8)  # noqa: E501
    ax1.set_title("A. Joint 7-R Global Sensitivity (S_Ti)", fontsize=10, fontweight="bold")
    for i in range(s_mat.shape[0]):
        for j in range(s_mat.shape[1]):
            v = s_mat[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color="white" if v > 0.55 else "#111111")  # noqa: E501
    fig.colorbar(im1, ax=ax1, label="Total-Order S_Ti", shrink=0.82)

    # Panel B: High-Dose LQL Divergence (LKB OARs only)
    lql = nl["lql_high_dose_oar_audit"]
    cfgs = ["1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"]  # noqa: E501
    pri_d = [100.0 * float(lql[c]["primary_le_8Gy"]["max_abs_delta_ntcp_lkb_only"]) for c in cfgs]
    exp_d = [100.0 * float(lql[c]["exploratory_gt_8Gy"]["max_abs_delta_ntcp_lkb_only"]) for c in cfgs]  # noqa: E501
    xc = np.arange(len(cfgs))
    ax2.bar(xc - 0.18, pri_d, width=0.35, color=_OKABE_ITO[2], label="Primary <=8 Gy/fx")
    ax2.bar(xc + 0.18, exp_d, width=0.35, color=_OKABE_ITO[3], label="Exploratory >8 Gy/fx")
    ax2.set_xticks(xc, [_CLIN_SHORT[c] for c in cfgs], fontsize=7.5)
    ax2.set_ylabel("Max |ΔNTCP| (LQL vs LQ, %)")
    ax2.set_title("B. High-Dose LQL Divergence (LKB OARs Only; Logistic N/A)", fontsize=10, fontweight="bold")  # noqa: E501
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: External Geometry Validation on 167 Unseen HNSCC Plans
    n167 = geo["openkbp_n167_3oar"]["roles"]
    roles_g = [("Standard\n70 Gy/35 fx", "S_std", "#888888"), ("Max-Control\nh1b_champion", "h1b_champion", _OKABE_ITO[3]), ("OAR-Sparing\nbest_h1a", "best_h1a", _OKABE_ITO[2])]  # noqa: E501
    xg = np.arange(len(roles_g))
    feas_g = [100.0 * float(n167[k]["feasible_frac"]) for _, k, _ in roles_g]
    ep_g = [100.0 * float(n167[k]["mean_p_plus_indep"]) for _, k, _ in roles_g]
    ax3.bar(xg - 0.18, feas_g, width=0.35, color=_OKABE_ITO[0], label="3-OAR Feasibility (%)")
    ax3.bar(xg + 0.18, ep_g, width=0.35, color=_OKABE_ITO[2], label="Mean P+_indep (%)")
    ax3.set_xticks(xg, [lbl for lbl, _, _ in roles_g], fontsize=8.5)
    ax3.set_ylim(0.0, 100.0)
    ax3.set_ylabel("Percentage (%)")
    ax3.set_title("C. External Validation on 167 Unseen HNSCC Plans", fontsize=10, fontweight="bold")  # noqa: E501
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(axis="y", alpha=0.25)

    # Panel D: Multi-Organ Event Dependence (rho_event) & Frechet Bounds
    p4b_sites = p4b["sites"]
    r_vals = [0.0, 0.25, 0.50]
    for idx_c, cid in enumerate(("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM")):
        rs = p4b_sites[cid]["rho_event_sensitivity"]
        ys = [100.0 * float(rs[f"rho_{rv:.2f}"]["p_comp_mpc"]) for rv in r_vals]
        ax4.plot(r_vals, ys, marker="o", lw=1.8, color=_OKABE_ITO[idx_c], label=_CLIN_SHORT[cid].replace("\n", " "))  # noqa: E501
    ax4.axhline(10.0, color="#000000", ls=":", lw=1.2, label="10% Safety Cap")
    ax4.set_xticks(r_vals, ["0.00", "0.25", "0.50"])
    ax4.set_xlabel(r"Inter-Organ Toxicity Event Correlation ($\rho_{\mathrm{event}}$)")
    ax4.set_ylabel("Adaptive Composite Toxicity (%)")
    ax4.set_title("D. Multi-Organ Event Correlation Sensitivity", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=7.8, loc="upper right")
    ax4.grid(alpha=0.25)

    fig.suptitle("Radiobiological Drivers, High-Dose Guardrails, & External Validation", fontsize=12, fontweight="bold")  # noqa: E501
    return save_fn(fig, out_dir, "fig5_7r_sensitivity_and_guardrails")


def copy_supplementary_figures(out_dir: Path) -> None:
    """Copy Phase 5 technical figures as Supplementary Figures S1-S4."""
    src_dir = REPO_ROOT / "results" / "phase5" / "figures"
    mapping = [
        ("fig1_pareto_frontiers", "supp_s1_pareto_frontiers"),
        ("fig2_lens2_lens3_mechanistic", "supp_s2_lens2_lens3_mechanistic"),
        ("fig3_phase4a_calibration_h1", "supp_s3_phase4a_calibration_h1"),
        ("fig5_phase5_sensitivity_suite", "supp_s4_phase5_sensitivity_suite"),
    ]
    for src_stem, dst_stem in mapping:
        for ext in (".png", ".svg"):
            p_src = src_dir / f"{src_stem}{ext}"
            if p_src.is_file():
                shutil.copy2(p_src, out_dir / f"{dst_stem}{ext}")
