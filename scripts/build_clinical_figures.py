"""Build 5 clinician-first main figures (300 dpi PNG + SVG) for Green Journal."""

from __future__ import annotations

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
    fig4_open_loop_vs_adaptive,
    fig5_sensitivity_and_guardrails,
)
from rfie.config import REPO_ROOT

_CFG_TITLES: tuple[tuple[str, str, str], ...] = (
    ("1A_HNSCC_Pure", "A. HNSCC (Parotid, Larynx, Cord, Brainstem)", "Larynx / Parotid"),
    ("1B_HNSCC_Hybrid", "B. HNSCC (+Dysphagia SPCM/SGL)", "SPCM / Larynx"),
    ("2A_NSCLC_Belderbos_RT", "C. NSCLC (KROG CRT Context; Belderbos Non-Conc. LKB)", "Esophagus"),
    ("2B_NSCLC_Huang_CRT", "D. NSCLC (KROG CRT Context; Huang Conc. CRT)", "Esophagus"),
    ("3_PROSTATE", "E. Localized Prostate (Rectum, Bladder)", "Rectum"),
    ("4_GBM", "F. Glioblastoma (Brainstem, Optic, Normal Brain)", "Brainstem"),
)


def _save_fig(fig: Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_svg, bbox_inches="tight")
    plt.close(fig)
    return [p_png.name, p_svg.name]


def _fig1_mechanistic_framework(out_dir: Path) -> list[str]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.axis("off")

    ax1.set_title("A. From Uniform 2 Gy/fx to Model-Derived & Adaptive Schedules", fontsize=10.2, fontweight="bold")  # noqa: E501
    boxes_l = [
        (0.05, 0.80, 0.90, 0.14, "#EEEEEE", "#555555", "Baseline: Standard Uniform RT (2 Gy/fx, Mon-Fri, 6-7 wks)"),  # noqa: E501
        (0.05, 0.60, 0.90, 0.14, "#E6F4F1", _OKABE_ITO[2], "1. Accelerated Escalating BID (HNSCC, NSCLC, GBM): counters Tk"),  # noqa: E501
        (0.05, 0.41, 0.90, 0.14, "#EBF3FA", _OKABE_ITO[0], "2. Moderately Hypofractionated Weekday (HNSCC+Dysphagia): 20-25 fx"),  # noqa: E501
        (0.05, 0.22, 0.90, 0.14, "#FFF4E5", _OKABE_ITO[1], "3. Spaced Escalating 7-fx (Prostate): exploits low \u03b1/\u03b2 = 1.5 Gy"),  # noqa: E501
        (0.05, 0.03, 0.90, 0.14, "#F9EBF2", _OKABE_ITO[4], "4. Weekly Biologically Adaptive RT: tracks volume & hypoxia"),  # noqa: E501
    ]
    for x, y, w, h, fc, ec, txt in boxes_l:
        ax1.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.4))  # noqa: E501
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#111111")  # noqa: E501

    ax2.set_title("B. Modelled Radiobiological & Normal-Tissue Mechanisms", fontsize=10.2, fontweight="bold")  # noqa: E501
    r_items = [
        "1. DNA Damage Repair (T\u2081/\u2082, sublethal damage)",
        "2. Accelerated Repopulation (lag T\u2096, doubling T\u2091ff)",
        "3. Hypoxia & Reoxygenation (f\u2095, OER)",
        "4. Intrinsic Radiosensitivity (\u03b1/\u03b2 tumour vs OAR)",
        "5. Clonogen Burden (\u03c1_clon)",
        "6. OAR Dose-Volume Tolerance (EQD2 / Phys. Dose, \u03c4_O)",
    ]
    for idx, txt in enumerate(r_items):
        yy = 0.85 - idx * 0.13
        ax2.add_patch(mpatches.FancyBboxPatch((0.04, yy), 0.45, 0.095, boxstyle="round,pad=0.015", fc="#F4F6F8", ec=_OKABE_ITO[0], lw=1.1))  # noqa: E501
        ax2.text(0.265, yy + 0.047, txt, ha="center", va="center", fontsize=7.6, color="#111111")
        target_y = 0.785 if idx < 5 else 0.505
        ax2.annotate("", xy=(0.56, target_y), xytext=(0.495, yy + 0.047), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#555555", "alpha": 0.75})  # noqa: E501
    ax2.annotate("", xy=(0.56, 0.505), xytext=(0.495, 0.64), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#555555", "alpha": 0.75})  # noqa: E501
    outputs = [
        (0.57, 0.69, _OKABE_ITO[2], "Tumour LQ/USC + Repop.\nBED \u2192 Clonogen SF \u2192 TCP"),
        (0.57, 0.41, _OKABE_ITO[3], "OAR Markov Repair\nDVH EQD2 \u2192 LKB / Logistic NTCP"),
        (0.57, 0.14, "#333333", "Composite Therapeutic Score\nP\u207a_indep = TCP \u00d7 \u220f(1 \u2212 NTCP_O)"),  # noqa: E501
    ]
    for x, y, ec, txt in outputs:
        ax2.add_patch(mpatches.FancyBboxPatch((x, y), 0.39, 0.19, boxstyle="round,pad=0.02", fc="#FFFFFF", ec=ec, lw=1.5))  # noqa: E501
        ax2.text(x + 0.195, y + 0.095, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#111111")  # noqa: E501
    ax2.annotate("", xy=(0.765, 0.34), xytext=(0.765, 0.405), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#333333"})  # noqa: E501
    ax2.annotate("", xy=(0.91, 0.34), xytext=(0.91, 0.685), arrowprops={"arrowstyle": "->", "lw": 1.4, "color": _OKABE_ITO[2], "connectionstyle": "arc3,rad=-0.22"})  # noqa: E501
    ax2.text(
        0.50, 0.02,
        "Note: Cell-cycle redistribution and immune reactivation are NOT explicitly modelled in RFIE v3.4.9a.",  # noqa: E501
        ha="center", va="bottom", fontsize=7.3, style="italic", color="#444444",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFDF5", "ec": "#CCCCCC"},
    )
    fig.suptitle("Conceptual Framework: Non-Uniform & Biologically Adaptive Radiotherapy", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig1_mechanistic_fractionation_framework")


def _fig2_calendar_gallery(out_dir: Path, metrics: dict[str, Any]) -> list[str]:
    fig, axes = plt.subplots(3, 2, figsize=(14.0, 11.4), constrained_layout=True)
    cfgs = metrics["configs"]
    for ax, (cid, title, _) in zip(axes.flat, _CFG_TITLES, strict=True):
        r_std = cfgs[cid]["roles"]["S_std"]
        r_h1a = cfgs[cid]["roles"]["best_h1a"]
        r_h1b = cfgs[cid]["roles"]["h1b_champion"]
        ax.bar(r_std["days"], r_std["doses_gy"], width=0.55, color="#CCCCCC", alpha=0.65, label="Standard Uniform RT")  # noqa: E501
        ax.bar(np.array(r_h1a["days"]) - 0.16, r_h1a["doses_gy"], width=0.30, color=_OKABE_ITO[2], alpha=0.92, label="OAR-Sparing (best_h1a)")  # noqa: E501
        ax.bar(np.array(r_h1b["days"]) + 0.16, r_h1b["doses_gy"], width=0.30, color=_OKABE_ITO[3], alpha=0.88, label="Max-Control (h1b_champ)")  # noqa: E501
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Treatment Day")
        ax.set_ylabel("Dose / fx (Gy)")
        ymax = max(max(r_std["doses_gy"]), max(r_h1a["doses_gy"]), max(r_h1b["doses_gy"]))
        ax.set_ylim(0.0, ymax * 1.42)
        note = (
            f"Std: {r_std['n_fx']}fx | {r_std['total_dose_gy']:.1f}Gy | {r_std['ott_days']:.0f}d | OAR {r_std['max_oar_ntcp_pct']:.1f}%\n"  # noqa: E501
            f"best_h1a: {r_h1a['n_fx']}fx | {r_h1a['total_dose_gy']:.1f}Gy | {r_h1a['ott_days']:.0f}d | ΔP+ {r_h1a['e_setB_delta_p_plus']:+.3f}\n"  # noqa: E501
            f"h1b_champ: {r_h1b['n_fx']}fx | {r_h1b['total_dose_gy']:.1f}Gy | {r_h1b['ott_days']:.0f}d | ΔP+ {r_h1b['e_setB_delta_p_plus']:+.3f}"  # noqa: E501
        )
        ax.text(0.98, 0.96, note, transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#CCCCCC", "alpha": 0.9})
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Day-by-Day Model-Derived Candidate Schedule Gallery Across Six Scenarios", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig2_top_schedules_calendar_gallery")


def _fig3_sf_and_oar(out_dir: Path, metrics: dict[str, Any]) -> list[str]:
    sites = [
        ("1A_HNSCC_Pure", "HNSCC (Standard OARs)"),
        ("2A_NSCLC_Belderbos_RT", "NSCLC (KROG/Belderbos LKB)"),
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
            ("best_h1a", _OKABE_ITO[2], "OAR-Sparing (best_h1a)"),
            ("h1b_champion", _OKABE_ITO[3], "Max-Control (h1b_champ)"),
        ):
            tr = cfg["roles"][role]["sf_trajectory"]
            ax_l.plot([p["day"] for p in tr], [p["log10_s_viable"] for p in tr], lw=1.8, color=col, label=r_lbl)  # noqa: E501
        ax_l.axvline(cfg["t_k_days"], color="#000000", ls=":", lw=1.1, label=f"Tk={cfg['t_k_days']:.0f}d")  # noqa: E501
        ax_l.set_title(f"{lbl}: Clonogen Surviving Fraction", fontsize=9.5, fontweight="bold")
        ax_l.set_ylabel("log10(N_viable / N_0)")
        if row_i == 3:
            ax_l.set_xlabel("Treatment Day")
        if row_i == 0:
            ax_l.legend(fontsize=7.2, loc="lower left")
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
        ax_r.set_ylabel("Per-Bin DVH LKB EQD2 (Gy)")
        ax_r.set_title(f"{lbl}: Exact Per-Bin DVH LKB EQD2", fontsize=9.5, fontweight="bold")
        ax_r.grid(axis="y", alpha=0.25)

    fig.suptitle("Clonogen Surviving Fraction Kinetics & Exact Per-Bin DVH LKB EQD2", fontsize=12, fontweight="bold")  # noqa: E501
    return _save_fig(fig, out_dir, "fig3_surviving_fraction_and_oar_eqd2")


def main() -> int:
    metrics = json.loads(
        (REPO_ROOT / "manuscript" / "green_journal" / "clinical_schedule_metrics.json").read_text(encoding="utf-8")  # noqa: E501
    )
    out_dir = REPO_ROOT / "manuscript" / "green_journal" / "figures"
    for old in (
        "fig1_revisiting_fractionation_7r_concept",
        "fig5_7r_sensitivity_and_guardrails",
    ):
        for ext in (".png", ".svg"):
            p_old = out_dir / f"{old}{ext}"
            if p_old.exists():
                p_old.unlink()
    _fig1_mechanistic_framework(out_dir)
    _fig2_calendar_gallery(out_dir, metrics)
    _fig3_sf_and_oar(out_dir, metrics)
    fig4_open_loop_vs_adaptive(out_dir, _save_fig)
    fig5_sensitivity_and_guardrails(out_dir, _save_fig)
    copy_supplementary_figures(out_dir)
    print(f"Generated 5 clinical figures + 4 supplementary figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
