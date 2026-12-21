"""Build 6 clinician-first, zero-jargon main figures (300 dpi PNG + SVG) for Green Journal."""
# ruff: noqa: RUF001

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from build_clinical_figures_part2 import (
    _OKABE_ITO,
    copy_supplementary_figures,
    fig5_open_loop_vs_adaptive,
    fig6_cell_cycle_immune_guardrails,
)
from rfie.config import REPO_ROOT

_CFG_TITLES: tuple[tuple[str, str], ...] = (
    ("1A_HNSCC_Pure", "A. HNSCC (Std OARs)"),
    ("1B_HNSCC_Hybrid", "B. HNSCC (+Dysphagia)"),
    ("2A_NSCLC_Belderbos_RT", "C. NSCLC (Belderbos LKB)"),
    ("2B_NSCLC_Huang_CRT", "D. NSCLC (Conc. CRT)"),
    ("3_PROSTATE", "E. Localized Prostate"),
    ("4_GBM", "F. Glioblastoma"),
)

_FAM_SHORT: dict[str, str] = {
    "Family 1 - Standard": "Std Uniform",
    "Family 2 - Clinical Altered": "Clinical Altered",
    "Family 3 - Front-Loaded": "Front-Loaded",
    "Family 4 - Back-Loaded": "Back-Loaded",
    "Family 5 - Alternating Hi-Lo": "Alt. Hi-Lo",
    "Family 6 - Macro-Ramps": "Macro-Ramps",
    "Family 7 - Spaced Hypo": "Spaced Hypo",
    "Family 8 - Priming+Boost G2M": "Prime+Boost",
    "Family 9 - Locked Tier 2": "Model-Optimised",
    "Family 10 - Adaptive MPC (Phase 4B)": "Adaptive RT",
}


def _save_fig(fig: Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_svg, bbox_inches="tight")
    plt.close(fig)
    return [p_png.name, p_svg.name]


def _fig1_study_design(out_dir: Path) -> list[str]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.axis("off")

    ax1.set_title("A. Four Solid Tumours & Evaluated Schedule Paradigms", fontsize=10.2, fontweight="bold")  # noqa: E501
    boxes_l = [
        (0.04, 0.81, 0.92, 0.14, "#EEEEEE", "#555555", "Reference: Standard Uniform RT (2.0 Gy/fx, Mon–Fri, 6–8 wks)"),  # noqa: E501
        (0.04, 0.62, 0.92, 0.14, "#E6F4F1", _OKABE_ITO[2], "HNSCC (α/β=10 Gy, Tₖ=28 d) · NSCLC (α/β=10 Gy, Tₖ=21 d)"),  # noqa: E501
        (0.04, 0.43, 0.92, 0.14, "#FFF4E5", _OKABE_ITO[1], "Localized Prostate (α/β=1.8 Gy, Tₖ=42 d) · Spaced Hypofx"),  # noqa: E501
        (0.04, 0.24, 0.92, 0.14, "#EBF3FA", _OKABE_ITO[0], "Glioblastoma (α/β=8 Gy, Tₖ=14 d) · Accelerated Delivery"),  # noqa: E501
        (0.04, 0.05, 0.92, 0.14, "#F9EBF2", _OKABE_ITO[4], "Weekly Biologically Adaptive RT (Volume + Hypoxia Tracking)"),  # noqa: E501
    ]
    for x, y, w, h, fc, ec, txt in boxes_l:
        ax1.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.4))  # noqa: E501
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111111")  # noqa: E501

    ax2.set_title("B. Core vs Exploratory Radiobiological Mechanisms", fontsize=10.2, fontweight="bold")  # noqa: E501
    r_items = [
        ("1. DNA Damage Repair (T₁/₂ = 1.0 h)", "#F4F6F8", _OKABE_ITO[0]),
        ("2. Accelerated Repopulation (lag Tₖ, Tₑff)", "#F4F6F8", _OKABE_ITO[0]),
        ("3. Hypoxia & Reoxygenation (fₕ, OER)", "#F4F6F8", _OKABE_ITO[0]),
        ("4. Intrinsic Radiosensitivity (α/β Tumour vs OAR)", "#F4F6F8", _OKABE_ITO[0]),
        ("5. Clonogen Burden (ρ = 10⁶ cells/cm³)", "#F4F6F8", _OKABE_ITO[0]),
        ("6. OAR DVH Tolerance (EQD2, LKB / Logistic)", "#F4F6F8", _OKABE_ITO[0]),
        ("7. Exploratory: G2/M Sync & Immune/Blood Index", "#FFFDF0", _OKABE_ITO[1]),
    ]
    for idx, (txt, fc, ec) in enumerate(r_items):
        yy = 0.87 - idx * 0.125
        ax2.add_patch(mpatches.FancyBboxPatch((0.03, yy), 0.48, 0.088, boxstyle="round,pad=0.012", fc=fc, ec=ec, lw=1.1))  # noqa: E501
        ax2.text(0.27, yy + 0.044, txt, ha="center", va="center", fontsize=7.25, color="#111111")
        if idx < 5:
            ax2.annotate("", xy=(0.56, 0.785), xytext=(0.515, yy + 0.044), arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#555555", "alpha": 0.7})  # noqa: E501
        if idx in (0, 3, 5):
            ax2.annotate("", xy=(0.56, 0.505), xytext=(0.515, yy + 0.044), arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#555555", "alpha": 0.7})  # noqa: E501
        if idx == 6:
            ax2.annotate("", xy=(0.56, 0.21), xytext=(0.515, yy + 0.044), arrowprops={"arrowstyle": "->", "lw": 1.0, "color": _OKABE_ITO[1], "ls": "--"})  # noqa: E501

    outputs = [
        (0.57, 0.69, _OKABE_ITO[2], "Tumour LQ / USC + Repop.\nBED → Clonogen SF → TCP"),
        (0.57, 0.41, _OKABE_ITO[3], "OAR Markov Repair\nDVH EQD2 → LKB / Logistic NTCP"),
        (0.57, 0.12, "#333333", "Composite Therapeutic Score\nP⁺ = TCP × ∏(1 − NTCP_O)"),
    ]
    for x, y, ec, txt in outputs:
        ax2.add_patch(mpatches.FancyBboxPatch((x, y), 0.40, 0.19, boxstyle="round,pad=0.02", fc="#FFFFFF", ec=ec, lw=1.5))  # noqa: E501
        ax2.text(x + 0.20, y + 0.095, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")  # noqa: E501
    ax2.annotate("", xy=(0.77, 0.315), xytext=(0.77, 0.405), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#333333"})  # noqa: E501
    ax2.annotate("", xy=(0.93, 0.315), xytext=(0.93, 0.685), arrowprops={"arrowstyle": "->", "lw": 1.4, "color": _OKABE_ITO[2], "connectionstyle": "arc3,rad=-0.20"})  # noqa: E501

    fig.suptitle("Study Design & Radiobiological Framework Across Four Solid Tumours", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig1_study_design_and_radiobiology")


def _fig2_taxonomy_heatmap(out_dir: Path) -> list[str]:
    p_tax = REPO_ROOT / "results" / "option_b" / "complete_schedule_taxonomy.csv"
    with p_tax.open(encoding="utf-8") as fh:
        tax_rows = list(csv.DictReader(fh))

    fams = list(_FAM_SHORT.keys())
    cfgs = [c for c, _ in _CFG_TITLES]
    mat = np.full((len(fams), len(cfgs)), np.nan)
    feas_flag = np.zeros_like(mat, dtype=bool)
    for j, cid in enumerate(cfgs):
        for i, fam in enumerate(fams):
            sub = [r for r in tax_rows if r["config"] == cid and r["family"] == fam]
            if not sub:
                continue
            feas = [r for r in sub if r["oar_feasible"] == "True"]
            if feas:
                best = max(feas, key=lambda x: float(x["p_plus_indep_baseline"] or 0.0))
                mat[i, j] = float(best["p_plus_indep_baseline"] or 0.0)
                feas_flag[i, j] = True
            else:
                mat[i, j] = -0.05

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)  # noqa: E501
    cmap = matplotlib.colormaps["YlGnBu"].copy()
    cmap.set_under("#F3DADA")
    im = ax1.imshow(mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=0.85)
    ax1.set_xticks(range(len(cfgs)), [t.split(". ", 1)[1] for _, t in _CFG_TITLES], rotation=18, ha="right", fontsize=8.0)  # noqa: E501
    ax1.set_yticks(range(len(fams)), [_FAM_SHORT[f] for f in fams], fontsize=8.2)
    for i in range(len(fams)):
        for j in range(len(cfgs)):
            v = mat[i, j]
            if np.isnan(v):
                txt, col = "—", "#777777"
            elif not feas_flag[i, j]:
                txt, col = "OAR Cap\nExceeded", "#8B2635"
            else:
                txt = f"{v:.3f}"
                col = "white" if v > 0.48 else "#111111"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=6.6, color=col, fontweight="bold" if feas_flag[i, j] and v > 0.40 else "normal")  # noqa: E501
    fig.colorbar(im, ax=ax1, label="Best OAR-Feasible Composite Score (P⁺)", shrink=0.85)
    ax1.set_title("A. 221-Schedule Taxonomy: Best Feasible P⁺ by Family", fontsize=10.0, fontweight="bold")  # noqa: E501

    # Panel B: Standard vs Front/Back-loaded vs Model-Optimised in 1A HNSCC & 3 Prostate
    picks = [
        ("HNSCC\nStd Uniform", "1A_HNSCC_Pure", "S_std", "#888888"),
        ("HNSCC\nFront-Loaded", "1A_HNSCC_Pure", "Front_42211_raw", _OKABE_ITO[0]),
        ("HNSCC\nBack-Loaded", "1A_HNSCC_Pure", "Back_11224_raw", _OKABE_ITO[1]),
        ("HNSCC\nMax-Control", "1A_HNSCC_Pure", "h1b_champion", _OKABE_ITO[2]),
        ("Prostate\nStd Uniform", "3_PROSTATE", "S_std", "#888888"),
        ("Prostate\nFront-Loaded", "3_PROSTATE", "Front_42211_raw", _OKABE_ITO[0]),
        ("Prostate\nBack-Loaded", "3_PROSTATE", "Back_11125_raw", _OKABE_ITO[1]),
        ("Prostate\nMax-Control", "3_PROSTATE", "h1b_champion", _OKABE_ITO[2]),
    ]
    vals, cols, xlbls, feas_l = [], [], [], []
    for lbl, cid, sname, col in picks:
        row = next(
            (r for r in tax_rows if r["config"] == cid and r["schedule_name"] == sname), None
        )
        vals.append(float(row["p_plus_indep_baseline"]) if row else 0.0)
        feas_l.append(row["oar_feasible"] == "True" if row else False)
        cols.append(col)
        xlbls.append(lbl)
    xp = np.arange(len(vals))
    bars = ax2.bar(xp, vals, color=cols, alpha=0.9, edgecolor=["#111111" if f else "#B00020" for f in feas_l], lw=1.2)  # noqa: E501
    for b, v, f in zip(bars, vals, feas_l, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}" + ("" if f else "*"), ha="center", va="bottom", fontsize=7.0)  # noqa: E501
    ax2.axvline(3.5, color="#555555", ls="--", lw=1.0)
    ax2.set_xticks(xp, xlbls, rotation=24, ha="right", fontsize=7.3)
    ax2.set_ylim(0.0, 0.96)
    ax2.set_ylabel("Composite Therapeutic Score (P⁺)")
    ax2.set_title("B. Winning vs Losing Patterns (* = OAR Cap Exceeded)", fontsize=9.8, fontweight="bold")  # noqa: E501
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Winning vs Losing Fractionation Archetypes Across 221 Evaluated Schedules", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig2_winning_vs_losing_taxonomy")


def _fig3_calendar_gallery(out_dir: Path, metrics: dict[str, Any]) -> list[str]:
    fig, axes = plt.subplots(3, 2, figsize=(14.0, 11.2), constrained_layout=True)
    cfgs = metrics["configs"]
    for ax, (cid, title) in zip(axes.flat, _CFG_TITLES, strict=True):
        r_std = cfgs[cid]["roles"]["S_std"]
        r_h1a = cfgs[cid]["roles"]["best_h1a"]
        r_h1b = cfgs[cid]["roles"]["h1b_champion"]
        ax.bar(r_std["days"], r_std["doses_gy"], width=0.55, color="#CCCCCC", alpha=0.65, label="Standard Uniform")  # noqa: E501
        ax.bar(np.array(r_h1a["days"]) - 0.16, r_h1a["doses_gy"], width=0.30, color=_OKABE_ITO[2], alpha=0.92, label="OAR-Sparing")  # noqa: E501
        ax.bar(np.array(r_h1b["days"]) + 0.16, r_h1b["doses_gy"], width=0.30, color=_OKABE_ITO[3], alpha=0.88, label="Max-Control")  # noqa: E501
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Treatment Day")
        ax.set_ylabel("Dose / fx (Gy)")
        ymax = max(max(r_std["doses_gy"]), max(r_h1a["doses_gy"]), max(r_h1b["doses_gy"]))
        ax.set_ylim(0.0, ymax * 1.44)
        note = (
            f"Std: {r_std['n_fx']}fx | {r_std['total_dose_gy']:.1f}Gy | {r_std['ott_days']:.0f}d | OAR {r_std['max_oar_ntcp_pct']:.1f}%\n"  # noqa: E501
            f"OAR-Sparing: {r_h1a['n_fx']}fx | {r_h1a['total_dose_gy']:.1f}Gy | {r_h1a['ott_days']:.0f}d | ΔP⁺ {r_h1a['e_setB_delta_p_plus']:+.3f}\n"  # noqa: E501
            f"Max-Control: {r_h1b['n_fx']}fx | {r_h1b['total_dose_gy']:.1f}Gy | {r_h1b['ott_days']:.0f}d | ΔP⁺ {r_h1b['e_setB_delta_p_plus']:+.3f}"  # noqa: E501
        )
        ax.text(0.98, 0.96, note, transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#CCCCCC", "alpha": 0.92})
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=7.6, loc="upper left")
    fig.suptitle("Day-by-Day Candidate Schedule Gallery Across Six Non-Pooled Configurations", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig3_top_schedules_calendar_gallery")


def _fig4_kinetics_and_oar(out_dir: Path, metrics: dict[str, Any]) -> list[str]:
    sites = [
        ("1A_HNSCC_Pure", "HNSCC (Std OARs)"),
        ("2A_NSCLC_Belderbos_RT", "NSCLC (Belderbos LKB)"),
        ("3_PROSTATE", "Localized Prostate"),
        ("4_GBM", "Glioblastoma"),
    ]
    oar_lbls = {
        "esophagus_acute_rt_alone_belderbos2005": "Esophagus (Belderbos LKB)",
        "parotid_contralateral": "Contralat. Parotid",
        "femoral_head_worst": "Worst Femoral Head",
    }
    fig, axes = plt.subplots(4, 2, figsize=(13.6, 12.6), constrained_layout=True)
    for row_i, (cid, lbl) in enumerate(sites):
        ax_l, ax_r = axes[row_i, 0], axes[row_i, 1]
        cfg = metrics["configs"][cid]
        for role, col, r_lbl in (
            ("S_std", "#666666", "Standard Uniform"),
            ("best_h1a", _OKABE_ITO[2], "OAR-Sparing"),
            ("h1b_champion", _OKABE_ITO[3], "Max-Control"),
        ):
            tr = cfg["roles"][role]["sf_trajectory"]
            ax_l.plot([p["day"] for p in tr], [p["log10_s_viable"] for p in tr], lw=1.8, color=col, label=r_lbl)  # noqa: E501
        ax_l.axvline(cfg["t_k_days"], color="#000000", ls=":", lw=1.1, label=f"Tₖ = {cfg['t_k_days']:.0f} d")  # noqa: E501
        ax_l.set_title(f"{lbl}: Clonogen Surviving Fraction", fontsize=9.5, fontweight="bold")
        ax_l.set_ylabel("log₁₀(N_viable / N₀)")
        if row_i == 3:
            ax_l.set_xlabel("Treatment Day")
        if row_i == 0:
            ax_l.legend(fontsize=7.3, loc="lower left")
        ax_l.grid(alpha=0.25)

        oars = list(cfg["roles"]["S_std"]["oars"].keys())
        xo = np.arange(len(oars))
        w = 0.25
        for k_i, (role, col) in enumerate((("S_std", "#888888"), ("best_h1a", _OKABE_ITO[2]), ("h1b_champion", _OKABE_ITO[3]))):  # noqa: E501
            vals = [
                float(cfg["roles"][role]["oars"][o]["eqd2_gy"])
                if cfg["roles"][role]["oars"][o].get("eqd2_gy") is not None
                else float(cfg["roles"][role]["oars"][o]["mean_physical_dose_gy"])
                for o in oars
            ]
            ax_r.bar(xo + (k_i - 1) * w, vals, width=w, color=col)
        ax_r.set_xticks(xo, [oar_lbls.get(o, o.replace("_", " ").title()) for o in oars], rotation=15, ha="right", fontsize=7.5)  # noqa: E501
        ax_r.set_ylabel("DVH LKB EQD2 (Gy)")
        ax_r.set_title(f"{lbl}: Per-Bin DVH LKB EQD2", fontsize=9.5, fontweight="bold")
        ax_r.grid(axis="y", alpha=0.25)

    fig.suptitle("Clonogen Surviving Fraction Kinetics & Exact Per-Bin DVH LKB EQD2", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig4_kinetics_and_oar_eqd2")


def main() -> int:
    metrics = json.loads(
        (REPO_ROOT / "manuscript" / "green_journal" / "clinical_schedule_metrics.json").read_text(encoding="utf-8")  # noqa: E501
    )
    out_dir = REPO_ROOT / "manuscript" / "green_journal" / "figures"
    for old in (
        "fig1_mechanistic_fractionation_framework",
        "fig2_top_schedules_calendar_gallery",
        "fig3_surviving_fraction_and_oar_eqd2",
        "fig4_open_loop_vs_adaptive_clinical_outcomes",
        "fig5_sensitivity_and_guardrails",
    ):
        for ext in (".png", ".svg"):
            p_old = out_dir / f"{old}{ext}"
            if p_old.exists():
                p_old.unlink()
    _fig1_study_design(out_dir)
    _fig2_taxonomy_heatmap(out_dir)
    _fig3_calendar_gallery(out_dir, metrics)
    _fig4_kinetics_and_oar(out_dir, metrics)
    fig5_open_loop_vs_adaptive(out_dir, _save_fig)
    fig6_cell_cycle_immune_guardrails(out_dir, _save_fig)
    copy_supplementary_figures(out_dir)
    print(f"Generated 6 clinical figures + 4 supplementary figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
