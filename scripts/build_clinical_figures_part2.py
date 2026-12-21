"""Clinician-first Figures 5 & 6 and Supplementary S1-S4 copies for Green Journal."""
# ruff: noqa: RUF001

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal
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
    "2A_NSCLC_Belderbos_RT": "NSCLC\n(Belderbos LKB)",
    "2B_NSCLC_Huang_CRT": "NSCLC\n(Conc. CRT)",
    "3_PROSTATE": "Prostate\n(Localized)",
    "4_GBM": "GBM\n(Primary)",
}


def fig5_open_loop_vs_adaptive(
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

    ol_keys = ["2B_NSCLC_Huang_CRT__Moderate_Sparing" if c == "2B_NSCLC_Huang_CRT" else c for c in cids]  # noqa: E501
    dp_h1a = [float(setb[k]["e_setB_delta_p_plus_best_h1a"]) for k in ol_keys]
    dp_h1b = [float(setb[k]["e_setB_delta_p_plus_h1b_champion"]) for k in ol_keys]
    dom_ol = [100.0 * float(setb[k]["p_setB_h1a_union"]) for k in ol_keys]
    b1 = ax1.bar(x - 0.18, dp_h1a, width=0.35, color=_OKABE_ITO[2], alpha=0.92, label="OAR-Sparing")
    b2 = ax1.bar(x + 0.18, dp_h1b, width=0.35, color=_OKABE_ITO[3], alpha=0.88, label="Max-Control")
    ax1.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax1.set_xticks(x, labels, fontsize=8)
    ax1.set_ylim(0.0, max(dp_h1b) * 1.28)
    ax1.set_ylabel("Expected Composite Score Gain (ΔP⁺)")
    ax1.set_title("A. Open-Loop Gain & Superiority Probability", fontsize=9.8, fontweight="bold")
    for r1, r2, dom in zip(b1, b2, dom_ol, strict=True):
        top = max(r1.get_height(), r2.get_height())
        ax1.text((r1.get_x() + r2.get_x() + r2.get_width()) / 2.0, top + 0.012, f"P(Sup.)\n{dom:.1f}%", ha="center", va="bottom", fontsize=6.9)  # noqa: E501
    ax1.legend(fontsize=7.6, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    p_std = [100.0 * float(sites[c]["hat_p_comp_std"]) for c in cids]
    p_mpc = [100.0 * float(sites[c]["hat_p_comp_mpc"]) for c in cids]
    ax2.bar(x - 0.18, p_std, width=0.35, color="#888888", label="Standard Uniform RT")
    ax2.bar(x + 0.18, p_mpc, width=0.35, color=_OKABE_ITO[0], label="Biologically Adaptive RT")
    ax2.axhline(10.0, color=_OKABE_ITO[3], ls="--", lw=1.3, label="10% Safety Cap")
    ax2.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax2.set_xticks(x, labels, fontsize=8)
    ax2.set_ylabel("Simulated Composite Toxicity (%)")
    ax2.set_title("B. Adaptive Composite Toxicity vs 10% Cap", fontsize=10, fontweight="bold")
    gbm_i = cids.index("4_GBM")
    ax2.text(gbm_i, max(p_std[gbm_i], p_mpc[gbm_i]) + 1.2, "0.00%→0.05%", ha="center", va="bottom", fontsize=6.9, color="#333333")  # noqa: E501
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)

    med_dp = [float(sites[c]["median_delta_p_plus_vs_std"]) for c in cids]
    eff = p4b["holm"]["efficacy_confirmed_by_site"]
    c_bars = [_OKABE_ITO[2] if eff.get(c, False) else _OKABE_ITO[3] if sites[c]["iut_components"]["i_veto"] else "#999999" for c in cids]  # noqa: E501
    bars_c = ax3.bar(x, med_dp, color=c_bars, alpha=0.9)
    ax3.axhline(0.0, color="#333333", lw=0.8)
    ax3.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax3.set_xticks(x, labels, fontsize=8)
    ax3.set_ylim(min(-0.14, min(med_dp) * 1.45), max(med_dp) * 1.28)
    ax3.set_ylabel("Median Paired ΔP⁺ (Adaptive − Std)")
    ax3.set_title("C. Weekly Adaptive Composite Score Gain", fontsize=10, fontweight="bold")
    for b, c, val in zip(bars_c, cids, med_dp, strict=True):
        if eff.get(c, False):
            v_hu = Decimal(str(val)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            lbl = f"+{v_hu}*"
        elif sites[c]["iut_components"]["i_veto"]:
            lbl = "Vetoed (>10%)"
        elif c == "4_GBM":
            lbl = "Safety-only"
        elif c == "1B_HNSCC_Hybrid":
            lbl = f"{val:+.3f} (Expl.)"
        else:
            lbl = "0.000 (Med≤0)"
        y_pos = val + 0.005 if val >= 0 else val - 0.006
        ax3.text(b.get_x() + b.get_width() / 2.0, y_pos, lbl, ha="center", va="bottom" if val >= 0 else "top", fontsize=7.0, fontweight="bold" if eff.get(c, False) else "normal")  # noqa: E501
    ax3.grid(axis="y", alpha=0.25)

    groups = [
        ("De-escalated (0.80–0.90×)", ("STD_0.80", "STD_0.90", "BREAK_0.85"), _OKABE_ITO[3]),
        ("Standard Cadence (1.00–1.10×)", ("STD_1.00", "STD_1.10"), _OKABE_ITO[0]),
        ("Accelerated", ("ACCEL_0.90", "ACCEL_1.00", "ACCEL_1.10"), _OKABE_ITO[2]),
        ("Break / Hypo", ("BREAK_1.00", "BREAK_1.10", "HYPO_FEWER_FX", "EARLY_STOP"), _OKABE_ITO[1]),  # noqa: E501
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
    return save_fn(fig, out_dir, "fig5_open_loop_vs_adaptive_outcomes")


def fig6_cell_cycle_immune_guardrails(
    out_dir: Path, save_fn: Callable[[Figure, Path, str], list[str]]
) -> list[str]:
    """Render 2x2 exploratory G2/M 3-tier, blood-dose index, Sobol, and LQL guardrail figure."""
    p_g2m = REPO_ROOT / "results" / "option_b" / "g2m_interval_sweep.csv"
    p_tax = REPO_ROOT / "results" / "option_b" / "complete_schedule_taxonomy.csv"
    gs = json.loads((REPO_ROOT / "results" / "phase5" / "phase5_global_sensitivity.json").read_text(encoding="utf-8"))  # noqa: E501
    nl = json.loads((REPO_ROOT / "results" / "phase5" / "phase5_ntcp_lql_w95_5.json").read_text(encoding="utf-8"))  # noqa: E501
    with p_g2m.open(encoding="utf-8") as fh:
        g2m_rows = list(csv.DictReader(fh))
    with p_tax.open(encoding="utf-8") as fh:
        tax_rows = list(csv.DictReader(fh))

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14.0, 9.4), constrained_layout=True)

    # Panel A: 24h-anchored 3-compartment G2/M arrest sensitivity for HNSCC (1A_HNSCC_Pure)
    h_rows = sorted([r for r in g2m_rows if r["config"] == "1A_HNSCC_Pure"], key=lambda x: int(x["gap_h"]))  # noqa: E501
    gaps = [int(r["gap_h"]) for r in h_rows]
    ax1.plot(gaps, [float(r["delta_log_kill_cons_b08"]) for r in h_rows], marker="o", lw=1.8, color=_OKABE_ITO[0], label="Conservative (b = 0.8)")  # noqa: E501
    ax1.plot(gaps, [float(r["delta_log_kill_mod_b18"]) for r in h_rows], marker="s", lw=1.8, color=_OKABE_ITO[1], label="Moderate (b = 1.8)")  # noqa: E501
    ax1.plot(gaps, [float(r["delta_log_kill_ideal_b35"]) for r in h_rows], marker="^", lw=1.8, color=_OKABE_ITO[2], label="Idealized Sync (b = 3.5)")  # noqa: E501
    ax1.axhline(0.0, color="#333333", ls=":", lw=1.0)
    ax1.set_xticks(gaps)
    ax1.set_xlabel("Priming-to-Boost Inter-Fraction Interval (h)")
    ax1.set_ylabel("Δ Log-Kill vs 24 h Baseline")
    ax1.set_title("A. 24 h-Anchored HNSCC G2/M Synchronization", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.6, loc="best")
    ax1.grid(alpha=0.25)

    # Panel B: Circulating Blood-Dose Ratio (R_blood) & NSCLC EDIC index
    b_picks = [
        ("HNSCC\nStd 35fx", "1A_HNSCC_Pure", "S_std", "#888888"),
        ("HNSCC\nHyperfx 68fx", "1A_HNSCC_Pure", "RTOG9003_Hyperfx", _OKABE_ITO[3]),
        ("HNSCC\nOAR-Sparing", "1A_HNSCC_Pure", "best_h1a", _OKABE_ITO[2]),
        ("NSCLC\nStd 30fx", "2A_NSCLC_Belderbos_RT", "S_std", "#888888"),
        ("NSCLC\nMax-Control", "2A_NSCLC_Belderbos_RT", "h1b_champion", _OKABE_ITO[3]),
        ("Prostate\nStd 39fx", "3_PROSTATE", "S_std", "#888888"),
        ("Prostate\nSBRT 5fx", "3_PROSTATE", "PACE_B_36.25Gy_5fx", _OKABE_ITO[2]),
        ("Prostate\nMax-Control", "3_PROSTATE", "h1b_champion", _OKABE_ITO[0]),
    ]
    r_vals, r_cols, r_lbls = [], [], []
    for lbl, cid, sname, col in b_picks:
        row = next(
            (r for r in tax_rows if r["config"] == cid and r["schedule_name"] == sname), None
        )
        r_vals.append(float(row["r_blood_vs_std"]) if row and row["r_blood_vs_std"] else 1.0)
        r_cols.append(col)
        r_lbls.append(lbl)
    xb = np.arange(len(r_vals))
    ax2.bar(xb, r_vals, color=r_cols, alpha=0.9)
    ax2.axhline(1.0, color="#000000", ls="--", lw=1.0)
    ax2.set_xticks(xb, r_lbls, rotation=24, ha="right", fontsize=7.2)
    ax2.set_ylabel("Relative Blood-Dose Factor (R_blood)")
    ax2.set_title("B. Exploratory Lymphocyte-Sparing Index (Ref = Std 1.0)", fontsize=9.8, fontweight="bold")  # noqa: E501
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: 4x10 Joint Tumour+OAR Sobol S_Ti Heatmap
    p_lbls = [
        "Intrinsic α", "Frac. β", "Tum. T₁/₂", "Repop. Tₖ", "Repop. Rate",
        "Hypoxic Frac.", "OER", "Clon. ρ", "OAR TD₅₀", "OAR T₁/₂",
    ]
    gs_sites = ["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"]
    s_mat = np.array([gs["sites"][c]["sobol_joint_tumour_plus_oar"]["S_Ti"] for c in gs_sites], dtype=float)  # noqa: E501
    im1 = ax3.imshow(s_mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(1.0, float(np.max(s_mat))))  # noqa: E501
    ax3.set_xticks(range(len(p_lbls)), p_lbls, rotation=28, ha="right", fontsize=7.4)
    ax3.set_yticks(range(len(gs_sites)), [_CLIN_SHORT[c].replace("\n", " ") for c in gs_sites], fontsize=8)  # noqa: E501
    ax3.set_title("C. Global Sensitivity (8 Tumour + 2 Shared OAR Params)", fontsize=9.6, fontweight="bold")  # noqa: E501
    for i in range(s_mat.shape[0]):
        for j in range(s_mat.shape[1]):
            v = s_mat[i, j]
            ax3.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color="white" if v > 0.55 else "#111111")  # noqa: E501
    fig.colorbar(im1, ax=ax3, label="Total-Order S_Ti", shrink=0.82)

    # Panel D: High-Dose LQL Divergence (LKB OARs only)
    lql = nl["lql_high_dose_oar_audit"]
    cfgs = ["1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"]  # noqa: E501
    pri_d = [100.0 * float(lql[c]["primary_le_8Gy"]["max_abs_delta_ntcp_lkb_only"]) for c in cfgs]
    exp_d = [100.0 * float(lql[c]["exploratory_gt_8Gy"]["max_abs_delta_ntcp_lkb_only"]) for c in cfgs]  # noqa: E501
    xc = np.arange(len(cfgs))
    ax4.bar(xc - 0.18, pri_d, width=0.35, color=_OKABE_ITO[2], label="Primary ≤8 Gy/fx")
    ax4.bar(xc + 0.18, exp_d, width=0.35, color=_OKABE_ITO[3], label="Exploratory >8 Gy/fx")
    ax4.set_xticks(xc, [_CLIN_SHORT[c] for c in cfgs], fontsize=7.5)
    ax4.set_ylabel("Max |ΔNTCP| (LQL vs LQ, %)")
    ax4.set_title("D. High-Dose LQL Guardrail (LKB OARs Only)", fontsize=9.8, fontweight="bold")
    ax4.legend(fontsize=8)
    ax4.grid(axis="y", alpha=0.25)

    fig.suptitle("Exploratory Cell-Cycle/Immune Extensions, Sensitivity Drivers & High-Dose Guardrails", fontsize=12, fontweight="bold")  # noqa: E501
    return save_fn(fig, out_dir, "fig6_cell_cycle_immune_and_guardrails")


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
