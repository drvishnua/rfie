# ruff: noqa: RUF001
"""Build v2.0.1 Green Journal Main Figs 3-4 & Supp Figs S2-S5 (300 dpi PNG + SVG)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from rfie.config import REPO_ROOT

mpl.use("Agg")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.3,
    "axes.titlesize": 9.1, "axes.titleweight": "bold", "axes.labelsize": 8.1,
    "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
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
    "1A_HNSCC_Pure": "HN\n(std.)", "1B_HNSCC_Hybrid": "HN\n(dysph.)",
    "2A_NSCLC_Belderbos_RT": "NSCLC\n(RT)", "2B_NSCLC_Huang_CRT": "NSCLC\n(CRT)*",
    "3_PROSTATE": "Prostate", "4_GBM": "GBM",
}


def _save(fig: mpl.figure.Figure, stem: str) -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(_OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(_OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(_OUT / f"{stem}.eps", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig3(led: dict[str, Any]) -> None:
    """Fig 3: 3-axis stacking, anatomy-clustered ΔP+, & split-unit immune preservation (M-10)."""
    p4a = led["phase4a_calibration_summary"]
    sw, sites = p4a["stacking_weights"], led["phase4b_mpc_summary"]["sites"]
    fig = plt.figure(figsize=(13.8, 4.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1.45, 0.72, 0.56], wspace=0.38)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c1, ax_c2 = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])

    ak = ("protocol_a_chronological", "protocol_c_experiment_clustered", "cell_line_5fold")
    al = ["Chrono.\n(n=2,568)", "Paper-clust.\n(510 canonical\nclusters)", "Cell-line\n(341 grp.)"]
    xa = np.arange(3)
    bot = np.zeros(3)
    for mn, col in (("LQ", _BLUE), ("LQL", _ORANGE), ("USC", _GREEN), ("IndRep", _SKY)):
        vals = np.array([sw[k][mn] * 100.0 for k in ak])
        ax_a.bar(xa, vals, 0.56, bottom=bot, color=col, label=mn)
        for xi, v, b0 in zip(xa, vals, bot, strict=True):
            if v >= 7.5:
                ax_a.text(float(xi), b0 + v / 2, f"{mn}\n{v:.1f}%", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")  # noqa: E501
        bot += vals
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(al)
    ax_a.set_ylim(0, 106)
    ax_a.set_ylabel("Stacking weight (%)")
    ax_a.set_title("A  Three-Axis Stacking\n(Internal Posterior-Draw Confirm.)")
    ax_a.legend(fontsize=6.3, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.20))  # noqa: E501

    xb = np.arange(len(_SITE_ORDER))
    meds = [sites[c]["anatomy_clustered_inference"]["median_delta_p_plus"] for c in _SITE_ORDER]
    lo = [meds[i] - sites[c]["anatomy_clustered_inference"]["median_delta_p_plus_ci95"][0] for i, c in enumerate(_SITE_ORDER)]  # noqa: E501
    hi = [sites[c]["anatomy_clustered_inference"]["median_delta_p_plus_ci95"][1] - meds[i] for i, c in enumerate(_SITE_ORDER)]  # noqa: E501
    cols = [_ORANGE if c == "2B_NSCLC_Huang_CRT" else (_BLUE if m > 0 else _SLATE) for c, m in zip(_SITE_ORDER, meds, strict=True)]  # noqa: E501
    ax_b.axhline(0.0, color="#0F172A", linewidth=0.8)
    ax_b.bar(xb, meds, 0.56, color=cols, alpha=0.88)
    ax_b.errorbar(xb, meds, yerr=[lo, hi], fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=3)
    ax_b.text(3, 0.04, "EXPL.\nVETOED\n(>10%)", ha="center", va="bottom", fontsize=5.6, color=_ORANGE, fontweight="bold")  # noqa: E501
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax_b.set_ylim(-0.27, 0.42)
    ax_b.set_ylabel("Anatomy-clustered median ΔP+ (95% CI)")
    ax_b.set_title("B  Adaptive Composite Benefit\n(N = 31 / 31 / 96 / 91 / 115 / 3)")

    # Split Panel C1 (% NSCLC EDIC > 4.0 Gy) and C2 (Prostate blood-pool dose [Gy])
    w = 0.34
    xc1 = np.arange(2)
    s1 = [sites["2A_NSCLC_Belderbos_RT"]["pct_edic_std_gt_4gy"], sites["2B_NSCLC_Huang_CRT"]["pct_edic_std_gt_4gy"]]  # noqa: E501
    m1 = [sites["2A_NSCLC_Belderbos_RT"]["pct_edic_mpc_gt_4gy"], sites["2B_NSCLC_Huang_CRT"]["pct_edic_mpc_gt_4gy"]]  # noqa: E501
    ax_c1.bar(xc1 - w / 2, s1, w, color=_SLATE, label="Standard")
    ax_c1.bar(xc1 + w / 2, m1, w, color=_SKY, label="EDIC-guarded")
    for xi, a, b in zip(xc1, s1, m1, strict=True):
        ax_c1.text(float(xi), max(a, b) + 0.7, f"{a:.1f}→{b:.1f}%", ha="center", fontsize=5.9, fontweight="bold")  # noqa: E501
    ax_c1.set_xticks(xc1)
    ax_c1.set_xticklabels(["NSCLC\n(RT)", "NSCLC\n(CRT)*"])
    ax_c1.set_ylim(0, 26)
    ax_c1.set_ylabel("Patients with EDIC > 4.0 Gy (%)")
    ax_c1.set_title("C1  Lung EDIC\n(% > 4.0 Gy)")
    ax_c1.legend(fontsize=6.2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)  # noqa: E501

    sp = sites["3_PROSTATE"]
    ax_c2.bar([-0.19, 0.19], [sp["d_blood_std_median_gy"], sp["d_blood_mpc_median_gy"]], 0.34, color=[_SLATE, _GREEN])  # noqa: E501
    ax_c2.text(-0.19, sp["d_blood_std_median_gy"] + 0.04, f"{sp['d_blood_std_median_gy']:.2f}", ha="center", fontsize=6.1, fontweight="bold")  # noqa: E501
    ax_c2.text(0.19, sp["d_blood_mpc_median_gy"] + 0.04, f"{sp['d_blood_mpc_median_gy']:.2f}", ha="center", fontsize=6.1, fontweight="bold")  # noqa: E501
    ax_c2.set_xticks([-0.19, 0.19])
    ax_c2.set_xticklabels(["Std.", "Adap."])
    ax_c2.set_ylim(0, 1.55)
    ax_c2.set_ylabel("Blood-pool dose (Gy)")
    ax_c2.set_title("C2  Prostate\nBlood Dose")
    fig.subplots_adjust(bottom=0.25)
    _save(fig, "fig3_calibration_and_adaptive_outcomes")


def build_fig4(led: dict[str, Any]) -> None:
    """Fig 4: 4th-R G2/M shift, ALL 10 Sobol S_Ti params, & split-unit LQL/dose-rate (M-10)."""
    win, p5 = led["winning_schedules"], led["phase5_sensitivity_summary"]
    fig = plt.figure(figsize=(14.0, 4.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.95, 1.45, 0.8, 0.8], wspace=0.35)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c1, ax_c2 = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])

    x = np.arange(len(_SITE_ORDER))
    dlift = [win[c]["roles"]["track_b_g2m_champion"]["tcp_eff"] - win[c]["roles"]["track_b_g2m_champion"]["tcp_base"] for c in _SITE_ORDER]  # noqa: E501
    ax_a.bar(x, dlift, 0.56, color=[_PURPLE if d >= 0 else _ORANGE for d in dlift])
    ax_a.axhline(0.0, color="#0F172A", linewidth=0.8)
    for xi, d in zip(x, dlift, strict=True):
        ax_a.text(float(xi), d + (0.002 if d >= 0 else -0.0045), f"{d:+.3f}", ha="center", fontsize=5.8, fontweight="bold")  # noqa: E501
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER], fontsize=6.5)
    ax_a.set_ylim(-0.032, 0.030)
    ax_a.set_ylabel("ΔTCP vs. 24 h baseline")
    ax_a.set_title("A  24-h Dark-Gap Ref. G2/M\nRedistribution Lift")

    # ALL 10 (8+2) joint Sobol S_Ti parameters!
    psites = ("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM")
    pkeys = ["alpha_s", "rho_t", "t_half_t", "t_k", "t_eff", "f_h0", "oer_alpha", "n0_clon", "oar_td50_mult", "oar_thalf_mult"]  # noqa: E501
    plbls = ["α_S", "α/β", "T₁/₂,T", "T_k", "T_eff", "f_H0", "OER_α", "N₀", "OAR\nTD50", "OAR\nT₁/₂"]  # noqa: E501
    mat = np.zeros((4, 10))
    for ri, cid in enumerate(psites):
        amap = {item["param"]: item["S_Ti"] for item in p5["global_sensitivity_joint_8plus2"][cid]["all_parameters"]}  # noqa: E501
        for ci, pk in enumerate(pkeys):
            mat[ri, ci] = amap.get(pk, 0.0)
    im = ax_b.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    for ri in range(4):
        for ci in range(10):
            ax_b.text(ci, ri, f"{mat[ri, ci]:.2f}", ha="center", va="center", fontsize=5.3, color="white" if mat[ri, ci] > 0.55 else "#0F172A")  # noqa: E501
    ax_b.set_xticks(np.arange(10))
    ax_b.set_xticklabels(plbls, rotation=32, ha="right", fontsize=6.2)
    ax_b.set_yticks(np.arange(4))
    ax_b.set_yticklabels([f"{_SITE_LBL[c].replace(chr(10), ' ')}\nρ={p5['global_sensitivity_joint_8plus2'][c]['morris_sobol_spearman_rho']:.2f}" for c in psites], fontsize=6.2)  # noqa: E501
    ax_b.set_title("B  All 10 Joint Sobol S_Ti\n(8 Tumour + 2 OAR Params)")
    fig.colorbar(im, ax=ax_b, fraction=0.042, pad=0.03)

    # Split C1: LQL vs LQ |ΔNTCP| (%) | C2: Active Dose-Rate ΔTCP (pp)
    lql_pct = [p5["lql_dose_rate_edic_audit"][c]["max_abs_delta_ntcp_lql_vs_lq"] * 100.0 for c in _SITE_ORDER]  # noqa: E501
    dr_pp = [(p5["lql_dose_rate_edic_audit"][c]["dose_rate_sensitivity"]["1440_gy_h"]["tcp_eot"] - p5["lql_dose_rate_edic_audit"][c]["dose_rate_sensitivity"]["60_gy_h"]["tcp_eot"]) * 100.0 for c in _SITE_ORDER]  # noqa: E501
    ax_c1.bar(x, lql_pct, 0.58, color=_ORANGE)
    for xi, v in zip(x, lql_pct, strict=True):
        ax_c1.text(float(xi), v + 0.35, f"{v:.1f}%", ha="center", fontsize=5.7, color=_ORANGE, fontweight="bold")  # noqa: E501
    ax_c1.set_xticks(x)
    ax_c1.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER], fontsize=6.1)
    ax_c1.set_ylim(0, 16)
    ax_c1.set_ylabel("Max |ΔNTCP| (%)")
    ax_c1.set_title("C1  High-Dose LQL\nvs. LQ Guardrail")

    ax_c2.bar(x, dr_pp, 0.58, color=_BLUE)
    for xi, v in zip(x, dr_pp, strict=True):
        ax_c2.text(float(xi), v + 0.2, f"{v:.1f}", ha="center", fontsize=5.7, color=_BLUE, fontweight="bold")  # noqa: E501
    ax_c2.set_xticks(x)
    ax_c2.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER], fontsize=6.1)
    ax_c2.set_ylim(0, 8.2)
    ax_c2.set_ylabel("ΔTCP (percentage points)")
    ax_c2.set_title("C2  Modelled Dose-Rate Sens.\n(1,440 vs. 60 Gy/h)")
    fig.subplots_adjust(bottom=0.22)
    _save(fig, "fig4_cell_cycle_sensitivity_and_guardrails")


def build_supp_s2_to_s5(led: dict[str, Any]) -> None:
    """Supp Figs S2-S5 with all legends strictly outside plotted data (m-11)."""
    vt, p4b, p5 = led["vault_taxonomy"], led["phase4b_mpc_summary"]["sites"], led["phase5_sensitivity_summary"]  # noqa: E501
    x = np.arange(len(_SITE_ORDER))

    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    for i, (k, lbl, col) in enumerate((("block_a2_half10", "Half-Gy 10 Gy/wk", _GOLD), ("block_a3_var6_15", "Variable 6–15 Gy/wk", _BLUE))):  # noqa: E501
        ax.bar(x + (i - 0.5) * 0.34, [vt[c][k]["max_p_plus"] for c in _SITE_ORDER], 0.32, color=col, alpha=0.35, label=f"{lbl} (max)")  # noqa: E501
        ax.bar(x + (i - 0.5) * 0.34, [vt[c][k]["median_p_plus"] for c in _SITE_ORDER], 0.32, color=col, label=f"{lbl} (median)")  # noqa: E501
    ax.set_xticks(x)
    ax.set_xticklabels([_SITE_LBL[c].replace("\n", " ") for c in _SITE_ORDER])
    ax.set_ylabel("Composite score (P+_indep)")
    ax.set_title("Supplementary Figure S2. Exhaustive Repeating-Weekday Score Ranges")
    ax.legend(fontsize=7.0, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _save(fig, "supp_s2_exhaustive_feasibility_landscapes")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    groups = [("Standard", _SLATE, ("STD_0.80", "STD_0.90", "STD_1.00", "STD_1.10")), ("Accel.", _BLUE, ("ACCEL_0.90", "ACCEL_1.00", "ACCEL_1.10")), ("Break", _GREEN, ("BREAK_0.85", "BREAK_1.00", "BREAK_1.10")), ("Hypo/Stop", _ORANGE, ("HYPO_FEWER_FX", "EARLY_STOP"))]  # noqa: E501
    bot = np.zeros(len(_SITE_ORDER))
    for glbl, col, keys in groups:
        vals = np.array([100.0 * sum(p4b[c]["temporal_action_distribution"].get(k, 0) for k in keys) / max(p4b[c]["total_decision_points"], 1) for c in _SITE_ORDER])  # noqa: E501
        ax1.bar(x, vals, 0.56, bottom=bot, color=col, label=glbl)
        bot += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER])
    ax1.set_ylabel("Share of weekly decisions (%)")
    ax1.set_title("A  Weekly Adaptive Action Mix")
    ax1.legend(fontsize=6.6, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.20))

    rhos = [0.0, 0.25, 0.50]
    for cid, col in (("1A_HNSCC_Pure", _BLUE), ("2A_NSCLC_Belderbos_RT", _GREEN), ("3_PROSTATE", _PURPLE), ("4_GBM", _SLATE)):  # noqa: E501
        d = p5["rho_event_sensitivity"][cid]
        ax2.plot(rhos, [d[f"rho_{r:.2f}"]["p_comp_mpc"] * 100.0 for r in rhos], marker="o", color=col, label=_SITE_LBL[cid].replace("\n", " "))  # noqa: E501
    ax2.set_xlabel("Between-organ event correlation (ρ_event)")
    ax2.set_ylabel("Adaptive composite toxicity (%)")
    ax2.set_title("B  Toxicity Robustness to Event Correlation")
    ax2.legend(fontsize=6.6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.20))
    fig.subplots_adjust(bottom=0.25)
    _save(fig, "supp_s3_adaptive_actions_and_rho_event")

    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    itdv = [p5["lql_dose_rate_edic_audit"][c]["edic_itdv_median_gy"] for c in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT")]  # noqa: E501
    mbd = [p5["lql_dose_rate_edic_audit"][c]["edic_scan_mbd_median_gy"] for c in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT")]  # noqa: E501
    xs = np.arange(2)
    ax.bar(xs - 0.17, itdv, 0.32, color=_GREEN, label="CT-grounded EDIC (ITDV / 61,800)")
    ax.bar(xs + 0.17, mbd, 0.32, color=_ORANGE, label="Uncorrected scan MBD")
    ax.axhline(4.0, color=_SLATE, linestyle="--", linewidth=0.9, label="4.0 Gy lymphopenia threshold")  # noqa: E501
    ax.set_xticks(xs)
    ax.set_xticklabels(["NSCLC (RT alone, n = 96)", "NSCLC (conc. CRT subset, n = 91)"])
    ax.set_ylabel("Median EDIC (Gy)")
    ax.set_ylim(0, 4.9)
    ax.set_title("Supplementary Figure S4. Whole-Body CT Blood-Volume Scaling")
    ax.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    _save(fig, "supp_s4_portpy_edic_scaling")

    ok = p5["openkbp_n167_sensitivity"]["roles"]
    fig = plt.figure(figsize=(13.2, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.34)
    ax1, ax1b, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    rnames, rlbls = ["S_std", "track_a_oar_sparing", "track_a_max_control"], ["Std.\nuniform", "OAR-\nsparing", "Max-\ncontrol"]  # noqa: E501
    xr = np.arange(3)
    f_vals = [ok[r]["pct_patients_3oar_feasible"] for r in rnames]
    p_vals = [ok[r]["mean_p_plus_3oar"] for r in rnames]
    ax1.bar(xr, f_vals, 0.56, color=_BLUE)
    for xi, v in zip(xr, f_vals, strict=True):
        ax1.text(float(xi), v + 1.5, f"{v:.1f}%", ha="center", fontsize=6.4, fontweight="bold")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(rlbls)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Patients meeting all 3 OAR limits (%)")
    ax1.set_title("A-1  OpenKBP 3-OAR Feasibility\n(n = 167 sensitivity)")
    ax1b.bar(xr, p_vals, 0.56, color=_GREEN)
    for xi, v in zip(xr, p_vals, strict=True):
        ax1b.text(float(xi), v + 0.02, f"{v:.3f}", ha="center", fontsize=6.4, fontweight="bold")
    ax1b.set_xticks(xr)
    ax1b.set_xticklabels(rlbls)
    ax1b.set_ylim(0, 1.0)
    ax1b.set_ylabel("Mean 3-OAR P+_indep (unitless, 0–1)")
    ax1b.set_title("A-2  OpenKBP 3-OAR Score\n(n = 167 sensitivity)")
    ax2.bar(x, [led["winning_schedules"][c]["convex_qp"]["d_total_rounded_gy"] for c in _SITE_ORDER], 0.54, color=_SKY)  # noqa: E501
    ax2.set_xticks(x)
    ax2.set_xticklabels([_SITE_LBL[c] for c in _SITE_ORDER], fontsize=6.5)
    ax2.set_ylabel("Rounded total dose (Gy)")
    ax2.set_title("B  Fixed-Dose Convex QP\n(0.000 Gy Post-Rounding Violation)")
    fig.subplots_adjust(bottom=0.22)
    _save(fig, "supp_s5_openkbp_n167_and_convex_qp")


def main() -> int:
    led = json.loads((_RES / "l2_manuscript_ledger.json").read_text(encoding="utf-8"))
    build_fig3(led)
    build_fig4(led)
    build_supp_s2_to_s5(led)
    print(f"Built Main Figs 3-4 & Supp S2-S5 -> {_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
