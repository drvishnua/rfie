# ruff: noqa: RUF001
"""Generate Level 2 Green Journal Figures 4-6 & Supp S1-S4 (300 dpi PNG + SVG)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from rfie.config import REPO_ROOT

mpl.use("Agg")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

_RES = REPO_ROOT / "results" / "level2"
_OUT = REPO_ROOT / "manuscript" / "green_journal_l2" / "figures"
_BLUE, _ORANGE, _GREEN, _SKY, _GOLD, _PURPLE, _SLATE = (
    "#0072B2", "#D55E00", "#009E73", "#56B4E9", "#E69F00", "#CC79A7", "#4A5568",
)
_SITE_ORDER = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_SITE_LBL = {
    "1A_HNSCC_Pure": "HN\n(std.)",
    "1B_HNSCC_Hybrid": "HN\n(dysph.)",
    "2A_NSCLC_Belderbos_RT": "NSCLC\n(RT)",
    "2B_NSCLC_Huang_CRT": "NSCLC\n(CRT)",
    "3_PROSTATE": "Prostate",
    "4_GBM": "GBM",
}


def _save(fig: mpl.figure.Figure, stem: str) -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(_OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig4(led: dict[str, Any]) -> None:
    """Figure 4: Multi-axis survival stacking & open-loop posterior confirmation."""
    p4a = led["phase4a_calibration_summary"]
    sw = p4a["stacking_weights"]
    ev = p4a["set_b_role_evaluations"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.3]})  # noqa: E501

    axes_keys = ("protocol_a_chronological", "protocol_c_experiment_clustered", "cell_line_5fold")
    axes_lbls = ["Chronological\n(≤2013 vs 2014–21)", "Experiment-\nclustered", "Cell-line\n(341 groups)"]  # noqa: E501
    x = np.arange(len(axes_keys))
    models = [("LQ", _BLUE), ("LQL", _ORANGE), ("USC", _GREEN), ("IndRep", _SKY)]
    bot = np.zeros(len(axes_keys))
    for mn, col in models:
        vals = np.array([sw[ak][mn] * 100.0 for ak in axes_keys])
        ax_a.bar(x, vals, 0.56, bottom=bot, color=col, label=mn)
        for xi, v, b0 in zip(x, vals, bot, strict=True):
            if v >= 7.0:
                ax_a.text(xi, b0 + v / 2, f"{mn}\n{v:.1f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")  # noqa: E501
        bot += vals
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(axes_lbls)
    ax_a.set_ylim(0, 105)
    ax_a.set_ylabel("Bayesian stacking weight (%)")
    ax_a.set_title("A  Validation-Axis Divergence (2,853 Direct SF)")
    ax_a.legend(fontsize=6.8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))  # noqa: E501

    xs = np.arange(len(_SITE_ORDER))
    w = 0.25
    oar_nw = [ev[c]["track_a_oar_sparing"]["p_h1b_strict_nw"] * 100.0 for c in _SITE_ORDER]
    max_dom = [ev[c]["track_a_max_control"]["p_h1a_dominance"] * 100.0 for c in _SITE_ORDER]
    cc_dom = [ev[c]["track_b_g2m_champion"]["p_h1a_dominance"] * 100.0 for c in _SITE_ORDER]
    ax_b.bar(xs - w, oar_nw, w, color=_GREEN, label="OAR-sparing (strict NW)")
    ax_b.bar(xs, max_dom, w, color=_BLUE, label="Max-control (dominance)")
    ax_b.bar(xs + w, cc_dom, w, color=_PURPLE, label="Cell-cycle co-opt. (dom.)")
    for xi, v in zip(xs - w, oar_nw, strict=True):
        ax_b.text(xi, v + 2.0, f"{v:.0f}%", ha="center", fontsize=6.0, color=_GREEN, fontweight="bold")  # noqa: E501
    ax_b.axhline(90.0, color=_SLATE, linestyle="--", linewidth=0.8, alpha=0.7)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax_b.set_ylim(0, 114)
    ax_b.set_ylabel("Posterior probability (%)")
    ax_b.set_title("B  Independent Posterior Confirmation (2,400 Draws)")
    ax_b.legend(fontsize=6.8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))  # noqa: E501

    fig.tight_layout()
    _save(fig, "fig4_survival_validation_and_open_loop_posterior")


def build_fig5(led: dict[str, Any]) -> None:
    """Figure 5: Weekly adaptive toxicity, efficacy (ΔP+), and lymphocyte preservation."""
    sites = led["phase4b_mpc_summary"]["sites"]
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.2, 4.3))
    x = np.arange(len(_SITE_ORDER))
    w = 0.34

    t_std = [sites[c]["hat_p_comp_std"] * 100.0 for c in _SITE_ORDER]
    t_mpc = [sites[c]["hat_p_comp_mpc"] * 100.0 for c in _SITE_ORDER]
    ax_a.bar(x - w / 2, t_std, w, color=_SLATE, label="Standard uniform")
    ax_a.bar(x + w / 2, t_mpc, w, color=_GREEN, label="Weekly adaptive")
    ax_a.axhline(10.0, color=_ORANGE, linestyle="--", linewidth=0.9, label="10% safety cap")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax_a.set_ylabel("Composite toxicity (%)")
    ax_a.set_title("A  Paired Composite Toxicity (4/4 Primary Pass)")
    ax_a.legend(fontsize=6.5, frameon=False)

    dp = [sites[c]["median_delta_p_plus_vs_std"] for c in _SITE_ORDER]
    cols = [_BLUE if v > 0 else (_ORANGE if v < 0 else _SLATE) for v in dp]
    ax_b.bar(x, dp, 0.56, color=cols)
    ax_b.axhline(0.0, color="#0F172A", linewidth=0.8)
    for xi, v in zip(x, dp, strict=True):
        ax_b.text(xi, v + (0.008 if v >= 0 else -0.015), f"{v:+.3f}", ha="center", fontsize=6.4, fontweight="bold")  # noqa: E501
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax_b.set_ylim(-0.09, 0.22)
    ax_b.set_ylabel("Median paired ΔP+ vs. standard")
    ax_b.set_title("B  Paired Efficacy (3/3 Primary Pass)")

    # Panel C: Real-patient CT-grounded EDIC > 4 Gy & Prostate blood-pool reduction
    labels = ["NSCLC (RT)\nEDIC > 4 Gy (%)", "NSCLC (CRT)\nEDIC > 4 Gy (%)", "Prostate\nBlood dose (×10 Gy)"]  # noqa: E501
    v_std = [
        sites["2A_NSCLC_Belderbos_RT"]["pct_edic_std_gt_4gy"],
        sites["2B_NSCLC_Huang_CRT"]["pct_edic_std_gt_4gy"],
        sites["3_PROSTATE"]["d_blood_std_median_gy"] * 10.0,
    ]
    v_mpc = [
        sites["2A_NSCLC_Belderbos_RT"]["pct_edic_mpc_gt_4gy"],
        sites["2B_NSCLC_Huang_CRT"]["pct_edic_mpc_gt_4gy"],
        sites["3_PROSTATE"]["d_blood_mpc_median_gy"] * 10.0,
    ]
    xc = np.arange(len(labels))
    ax_c.bar(xc - w / 2, v_std, w, color=_SLATE, label="Standard")
    ax_c.bar(xc + w / 2, v_mpc, w, color=_SKY, label="Adaptive (EDIC-gated)")
    for xi, a, b in zip(xc, v_std, v_mpc, strict=True):
        ax_c.text(xi, max(a, b) + 0.8, f"{a:.1f}→{b:.1f}", ha="center", fontsize=6.3, fontweight="bold")  # noqa: E501
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(labels, fontsize=7.0)
    ax_c.set_ylim(0, 26)
    ax_c.set_ylabel("Exposure (% patients or dGy)")
    ax_c.set_title("C  CT-Grounded Lymphocyte Preservation")
    ax_c.legend(fontsize=6.5, frameon=False)

    fig.tight_layout()
    _save(fig, "fig5_weekly_adaptive_outcomes_and_edic")


def build_fig6(led: dict[str, Any]) -> None:
    """Figure 6: 4th-R G2/M lift, joint Sobol sensitivity, and LQL / dose-rate guardrails."""
    win = led["winning_schedules"]
    p5 = led["phase5_sensitivity_summary"]
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.2, 4.3))

    # Panel A: 4th-R TCP shift (track_b tcp_eff - tcp_base)
    x = np.arange(len(_SITE_ORDER))
    dlift = [win[c]["roles"]["track_b_g2m_champion"]["tcp_eff"] - win[c]["roles"]["track_b_g2m_champion"]["tcp_base"] for c in _SITE_ORDER]  # noqa: E501
    ax_a.bar(x, dlift, 0.56, color=[_PURPLE if d >= 0 else _ORANGE for d in dlift])
    ax_a.axhline(0.0, color="#0F172A", linewidth=0.8)
    for xi, d in zip(x, dlift, strict=True):
        ax_a.text(xi, d + (0.002 if d >= 0 else -0.004), f"{d:+.3f}", ha="center", fontsize=6.4, fontweight="bold")  # noqa: E501
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax_a.set_ylim(-0.032, 0.030)
    ax_a.set_ylabel("ΔTCP vs. 24 h baseline")
    ax_a.set_title("A  24 h-Anchored G2/M Redistribution")

    # Panel B: Sobol S_Ti heatmap (primary 4 sites x key parameters)
    psites = ("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM")
    plbls = ["α_S", "ρ_T (α/β)", "N₀", "T_k", "T_eff", "f_H0", "OAR TD50"]
    pkeys = ["alpha_s", "rho_t", "n0_clon", "t_k", "t_eff", "f_h0", "oar_td50_mult"]
    mat = np.zeros((len(psites), len(pkeys)))
    for ri, cid in enumerate(psites):
        amap = {item["param"]: item["S_Ti"] for item in p5["global_sensitivity_joint_8plus2"][cid]["all_parameters"]}  # noqa: E501
        for ci, pk in enumerate(pkeys):
            mat[ri, ci] = amap.get(pk, 0.0)
    im = ax_b.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            ax_b.text(ci, ri, f"{mat[ri, ci]:.2f}", ha="center", va="center", fontsize=6.0, color="white" if mat[ri, ci] > 0.55 else "#0F172A")  # noqa: E501
    ax_b.set_xticks(np.arange(len(plbls)))
    ax_b.set_xticklabels(plbls, rotation=30, ha="right", fontsize=6.8)
    ax_b.set_yticks(np.arange(len(psites)))
    ax_b.set_yticklabels([f"{_SITE_LBL[c].replace(chr(10), ' ')}\n(ρ={p5['global_sensitivity_joint_8plus2'][c]['morris_sobol_spearman_rho']:.2f})" for c in psites], fontsize=6.6)  # noqa: E501
    ax_b.set_title("B  Joint 8+2 Sobol S_Ti (Morris ρ)")
    fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)

    # Panel C: LQL max |ΔNTCP| & active dose-rate ΔTCP (1,440 vs 60 Gy/h)
    lql_pct = [p5["lql_dose_rate_edic_audit"][c]["max_abs_delta_ntcp_lql_vs_lq"] * 100.0 for c in _SITE_ORDER]  # noqa: E501
    dr_dtcp = [(p5["lql_dose_rate_edic_audit"][c]["dose_rate_sensitivity"]["1440_gy_h"]["tcp_eot"] - p5["lql_dose_rate_edic_audit"][c]["dose_rate_sensitivity"]["60_gy_h"]["tcp_eot"]) * 100.0 for c in _SITE_ORDER]  # noqa: E501
    w = 0.36
    ax_c.bar(x - w / 2, lql_pct, w, color=_ORANGE, label="LQL vs. LQ |ΔNTCP| (%)")
    ax_c.bar(x + w / 2, dr_dtcp, w, color=_BLUE, label="1,440 vs. 60 Gy/h ΔTCP (pp)")
    for xi, lv, dv in zip(x, lql_pct, dr_dtcp, strict=True):
        ax_c.text(xi - w / 2, lv + 0.3, f"{lv:.1f}", ha="center", fontsize=5.8, color=_ORANGE)
        if dv >= 0.5:
            ax_c.text(xi + w / 2, dv + 0.3, f"{dv:.1f}", ha="center", fontsize=5.8, color=_BLUE)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax_c.set_ylabel("Magnitude (% or percentage pts)")
    ax_c.set_title("C  High-Dose LQL & Active Dose-Rate Guardrails")
    ax_c.legend(fontsize=6.4, frameon=False)

    fig.tight_layout()
    _save(fig, "fig6_cell_cycle_dose_rate_and_guardrails")


def build_supp_figures(led: dict[str, Any]) -> None:
    """Supplementary Figures S1-S4."""
    vt = led["vault_taxonomy"]
    p4b = led["phase4b_mpc_summary"]["sites"]
    p5 = led["phase5_sensitivity_summary"]

    # S1: Exhaustive P+ range across A1/A2/A3
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(_SITE_ORDER))
    for i, (k, lbl, col) in enumerate((("block_a2_half10", "Half-Gy 10 Gy/wk", _GOLD), ("block_a3_var6_15", "Variable 6–15 Gy/wk", _BLUE))):  # noqa: E501
        meds = [vt[c][k]["median_p_plus"] for c in _SITE_ORDER]
        maxs = [vt[c][k]["max_p_plus"] for c in _SITE_ORDER]
        ax.bar(x + (i - 0.5) * 0.34, maxs, 0.32, color=col, alpha=0.35, label=f"{lbl} (max)")
        ax.bar(x + (i - 0.5) * 0.34, meds, 0.32, color=col, label=f"{lbl} (median)")
    ax.set_xticks(x)
    ax.set_xticklabels([_SITE_LBL[c].replace("\n", " ") for c in _SITE_ORDER])
    ax.set_ylabel("Composite score (P+)")
    ax.set_title("Supplementary Figure S1. Exhaustive Repeating-Weekday Score Ranges")
    ax.legend(fontsize=7.2, frameon=False, ncol=2)
    _save(fig, "supp_s1_exhaustive_feasibility_landscapes")

    # S2: Adaptive action distribution & rho_event robustness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0))
    groups = [("Standard", _SLATE, ("STD_0.80", "STD_0.90", "STD_1.00", "STD_1.10")), ("Accel.", _BLUE, ("ACCEL_0.90", "ACCEL_1.00", "ACCEL_1.10")), ("Break", _GREEN, ("BREAK_0.85", "BREAK_1.00", "BREAK_1.10")), ("Hypo / Stop", _ORANGE, ("HYPO_FEWER_FX", "EARLY_STOP"))]  # noqa: E501
    bot = np.zeros(len(_SITE_ORDER))
    for glbl, col, keys in groups:
        vals = np.array([
            100.0 * sum(p4b[c]["temporal_action_distribution"].get(k, 0) for k in keys) / max(p4b[c]["total_decision_points"], 1)  # noqa: E501
            for c in _SITE_ORDER
        ])
        ax1.bar(x, vals, 0.58, bottom=bot, color=col, label=glbl)
        bot += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax1.set_ylabel("Share of weekly decisions (%)")
    ax1.set_title("A  Weekly Adaptive Action Mix")
    ax1.legend(fontsize=6.8, frameon=False, ncol=2)

    rhos = [0.0, 0.25, 0.50]
    for cid, col in (("1A_HNSCC_Pure", _BLUE), ("2A_NSCLC_Belderbos_RT", _GREEN), ("3_PROSTATE", _PURPLE), ("4_GBM", _SLATE)):  # noqa: E501
        d = p5["rho_event_sensitivity"][cid]
        ax2.plot(rhos, [d[f"rho_{r:.2f}"]["p_comp_mpc"] * 100.0 for r in rhos], marker="o", color=col, label=_SITE_LBL[cid].replace("\n", " "))  # noqa: E501
    ax2.set_xlabel("Between-organ event correlation (ρ_event)")
    ax2.set_ylabel("Adaptive composite toxicity (%)")
    ax2.set_title("B  Toxicity Robustness to Event Correlation")
    ax2.legend(fontsize=6.8, frameon=False)
    fig.tight_layout()
    _save(fig, "supp_s2_adaptive_actions_and_rho_event")

    # S3: Real MSKCC PortPy.AI EDIC_itdv vs EDIC_scan_mbd
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    itdv = [p5["lql_dose_rate_edic_audit"][c]["edic_itdv_median_gy"] for c in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT")]  # noqa: E501
    mbd = [p5["lql_dose_rate_edic_audit"][c]["edic_scan_mbd_median_gy"] for c in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT")]  # noqa: E501
    xs = np.arange(2)
    ax.bar(xs - 0.17, itdv, 0.32, color=_GREEN, label="CT-grounded EDIC (ITDV / 61,800)")
    ax.bar(xs + 0.17, mbd, 0.32, color=_ORANGE, label="Uncorrected scan MBD")
    ax.axhline(4.0, color=_SLATE, linestyle="--", linewidth=0.9, label="4.0 Gy lymphopenia threshold")  # noqa: E501
    ax.set_xticks(xs)
    ax.set_xticklabels(["NSCLC (RT alone, n = 96)", "NSCLC (conc. CRT, n = 91)"])
    ax.set_ylabel("Median EDIC (Gy)")
    ax.set_title("Supplementary Figure S3. Whole-Body CT Blood-Volume Scaling (MSKCC PortPy.AI)")
    ax.legend(fontsize=7.0, frameon=False)
    _save(fig, "supp_s3_portpy_edic_scaling")

    # S4: OpenKBP N=167 overlapping 3-OAR sensitivity & QP check
    ok = p5["openkbp_n167_sensitivity"]["roles"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
    rnames = ["S_std", "track_a_oar_sparing", "track_a_max_control"]
    rlbls = ["Standard\nuniform", "OAR-sparing\n23 fx", "Max-control\n32 fx"]
    xr = np.arange(3)
    ax1.bar(xr - 0.17, [ok[r]["pct_patients_3oar_feasible"] for r in rnames], 0.32, color=_BLUE, label="Patients feasible (%)")  # noqa: E501
    ax1.bar(xr + 0.17, [ok[r]["mean_p_plus_3oar"] * 100.0 for r in rnames], 0.32, color=_GREEN, label="Mean 3-OAR P+ (×100)")  # noqa: E501
    ax1.set_xticks(xr)
    ax1.set_xticklabels(rlbls)
    ax1.set_ylabel("Percent / score × 100")
    ax1.set_title("A  OpenKBP 3-OAR Sensitivity (n = 167)")
    ax1.legend(fontsize=6.8, frameon=False)

    qp_d = [led["winning_schedules"][c]["convex_qp"]["d_total_rounded_gy"] for c in _SITE_ORDER]
    ax2.bar(x, qp_d, 0.54, color=_SKY)
    ax2.set_xticks(x)
    ax2.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax2.set_ylabel("Rounded total dose (Gy)")
    ax2.set_title("B  Fixed-Dose Convex QP (0.000 Violation)")
    fig.tight_layout()
    _save(fig, "supp_s4_openkbp_n167_and_convex_qp")


def main() -> int:
    led = json.loads((_RES / "l2_manuscript_ledger.json").read_text(encoding="utf-8"))
    build_fig4(led)
    build_fig5(led)
    build_fig6(led)
    build_supp_figures(led)
    print(f"Built Figures 4-6 & Supp S1-S4 -> {_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
