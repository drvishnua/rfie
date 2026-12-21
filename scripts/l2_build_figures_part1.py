# ruff: noqa: RUF001
"""Generate Level 2 Green Journal Figures 1-3 (300 dpi PNG + SVG, clinician-first)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from rfie.config import REPO_ROOT

mpl.use("Agg")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

_RES = REPO_ROOT / "results" / "level2"
_OUT = REPO_ROOT / "manuscript" / "green_journal_l2" / "figures"

# Colorblind-accessible Okabe-Ito inspired palette
_BLUE = "#0072B2"
_ORANGE = "#D55E00"
_GREEN = "#009E73"
_SKY = "#56B4E9"
_GOLD = "#E69F00"
_PURPLE = "#CC79A7"
_SLATE = "#4A5568"
_LIGHT = "#F1F5F9"

_SITE_ORDER = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_SITE_SHORT = {
    "1A_HNSCC_Pure": "Head & Neck\n(standard)",
    "1B_HNSCC_Hybrid": "Head & Neck\n(dysphagia)",
    "2A_NSCLC_Belderbos_RT": "Lung NSCLC\n(RT alone)",
    "2B_NSCLC_Huang_CRT": "Lung NSCLC\n(conc. CRT)",
    "3_PROSTATE": "Prostate\n(localized)",
    "4_GBM": "Glioblastoma\n(synthetic)",
}


def _save(fig: mpl.figure.Figure, stem: str) -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(_OUT / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _box(
    ax: Any, x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str,
    tc: str = "#1E293B", fs: float = 7.0,
) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.1,
    ))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs + 0.4, fontweight="bold", color=tc)  # noqa: E501
    if body:
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs - 0.3, color="#334155")  # noqa: E501


def _arrow(ax: Any, x0: float, y0: float, x1: float, y1: float, color: str = _SLATE) -> None:
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>,head_length=4,head_width=2.5",
        color=color, linewidth=1.1, mutation_scale=1.0,
    ))


def build_fig1() -> None:
    """Figure 1: Multi-source inclusion/exclusion funnel & unified radiobiology framework."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})  # noqa: E501
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax_a.text(0.0, 0.96, "A  Multi-Source Data Inclusion & Exclusion Funnel", fontsize=10, fontweight="bold", color="#0F172A")  # noqa: E501
    # Branch 1: In vitro
    _box(ax_a, 0.01, 0.72, 0.28, 0.16, "In Vitro Survival", "4,220 raw records\n(PIDE, STOREDB, CLARIFi, Matsui)", "#EBF4FF", _BLUE)  # noqa: E501
    _arrow(ax_a, 0.30, 0.80, 0.35, 0.80, _BLUE)
    _box(ax_a, 0.36, 0.72, 0.26, 0.16, "Photon-Confirmed", "3,133 photon rows\n(1,087 non-photon/dup. excl.)", "#EBF4FF", _BLUE)  # noqa: E501
    _arrow(ax_a, 0.63, 0.80, 0.68, 0.80, _BLUE)
    _box(ax_a, 0.69, 0.72, 0.30, 0.16, "2,853 Direct SF Rows", "100% dated; 341 cell-line grp.\n≤2013 (1,960) vs 2014–21 (608)", "#DBEAFE", _BLUE)  # noqa: E501

    # Branch 2: Real MSKCC PortPy.AI
    _box(ax_a, 0.01, 0.42, 0.28, 0.21, "Real Clinical Plans\n(MSKCC PortPy.AI)", "Lung: 201 inspected\nProstate: 129 inspected", "#ECFDF5", _GREEN)  # noqa: E501
    _arrow(ax_a, 0.30, 0.525, 0.35, 0.525, _GREEN)
    _box(ax_a, 0.36, 0.42, 0.26, 0.21, "Complete OAR + Body", "Lung: 99 complete\n(3 misalign. excl.)\nProstate: 115 complete", "#ECFDF5", _GREEN)  # noqa: E501
    _arrow(ax_a, 0.63, 0.525, 0.68, 0.525, _GREEN)
    _box(ax_a, 0.69, 0.42, 0.30, 0.21, "Aligned Real Cohorts", "NSCLC: n = 96 RT / 91 CRT\nProstate: n = 115 localized\nWhole-body CT → exact EDIC", "#D1FAE5", _GREEN)  # noqa: E501

    # Branch 3: OpenKBP + GBM
    _box(ax_a, 0.01, 0.12, 0.28, 0.21, "Synthetic Benchmarks", "OpenKBP HNSCC: 200 plans\nGlioblastoma: no public RTDOSE", "#FFF7ED", _ORANGE)  # noqa: E501
    _arrow(ax_a, 0.30, 0.225, 0.35, 0.225, _ORANGE)
    _box(ax_a, 0.36, 0.12, 0.26, 0.21, "Contour & Baseline QC", "78 complete 4-OAR HNSCC\n(47 baseline-infeas. arch.)\n167 three-OAR sensitivity", "#FFF7ED", _ORANGE)  # noqa: E501
    _arrow(ax_a, 0.63, 0.225, 0.68, 0.225, _ORANGE)
    _box(ax_a, 0.69, 0.12, 0.30, 0.21, "Primary & Sens. Sets", "HNSCC primary: n = 31\nGBM: 3-tier synthetic DVH\n(safety-primary exploratory)", "#FFEDD5", _ORANGE)  # noqa: E501

    ax_a.text(0.50, 0.04, "Tumour priors: HNSCC α/β = 10 Gy (Tₖ 28 d)  ·  NSCLC α/β = 10 Gy (Tₖ 21 d)  ·  Prostate α/β = 1.8 Gy (Tₖ 42 d)  ·  GBM α/β = 8 Gy (Tₖ 14 d)", ha="center", va="center", fontsize=6.6, color="#334155")  # noqa: E501

    # Panel B: Unified Radiobiology Framework
    ax_b.text(0.0, 0.96, "B  Unified Radiobiology & Discovery Workflow", fontsize=10, fontweight="bold", color="#0F172A")  # noqa: E501
    rs = [
        ("Repair", "Markov incomplete repair", "#EFF6FF", _BLUE),
        ("Repopulation", "Site-specific Tₖ & T_eff", "#EFF6FF", _BLUE),
        ("Reoxygenation", "Hypoxic fraction dynamics", "#EFF6FF", _BLUE),
        ("Redistribution (4th R)", "24 h-anchored G2/M ODE", "#F5F3FF", _PURPLE),
        ("Radiosensitivity", "α/β & 4-model stacking", "#EFF6FF", _BLUE),
        ("Immune (6th R)", "CT EDIC & cGAS–STING", "#ECFDF5", _GREEN),
        ("3D OAR Tolerance", "16 LKB / logistic ceilings", "#FFF7ED", _ORANGE),
    ]
    for idx, (t, b, fc, ec) in enumerate(rs):
        y = 0.80 - idx * 0.105
        _box(ax_b, 0.02, y, 0.42, 0.085, t, b, fc, ec, fs=6.4)
        _arrow(ax_b, 0.45, y + 0.042, 0.54, 0.62 if idx < 3 else (0.43 if idx < 5 else 0.24), ec)

    _box(ax_b, 0.55, 0.68, 0.43, 0.16, "1. Exhaustive Screening", "153,742 schedules\n976 int. 10 Gy/wk profiles", _LIGHT, _SLATE, fs=6.8)  # noqa: E501
    _arrow(ax_b, 0.765, 0.67, 0.765, 0.58, _SLATE)
    _box(ax_b, 0.55, 0.41, 0.43, 0.16, "2. Multi-Objective Discovery", "Non-uniform doses, gaps &\ndose rate (60–1,440 Gy/h)", "#DBEAFE", _BLUE, fs=6.8)  # noqa: E501
    _arrow(ax_b, 0.765, 0.40, 0.765, 0.31, _SLATE)
    _box(ax_b, 0.55, 0.14, 0.43, 0.16, "3. Weekly Adaptive RT", "Blinded noisy vol./hypoxia\n+ live EDIC ceiling guard", "#D1FAE5", _GREEN, fs=6.8)  # noqa: E501
    ax_b.text(0.765, 0.06, "All 6 cohorts evaluated non-pooled", ha="center", va="center", fontsize=6.6, style="italic", color="#475569")  # noqa: E501

    fig.subplots_adjust(wspace=0.06)
    _save(fig, "fig1_study_design_and_data_flow")


def build_fig2(led: dict[str, Any]) -> None:
    """Figure 2: Winning vs losing exhaustive schedules & binding-OAR failure modes."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1.05, 1.25]})  # noqa: E501
    vt = led["vault_taxonomy"]
    y = np.arange(len(_SITE_ORDER))
    h = 0.25

    a1_p, a2_p, a3_p = [], [], []
    for cid in _SITE_ORDER:
        v = vt[cid]
        a1k = next(k for k in v if k.startswith("block_a1_") and k.endswith("_unique_profiles"))
        a1_p.append(v[a1k]["pct_feasible"])
        a2_p.append(v["block_a2_half10"]["pct_feasible"])
        a3_p.append(v["block_a3_var6_15"]["pct_feasible"])

    ax_a.barh(y + h, a1_p, h, color=_ORANGE, label="Integer 10 Gy/wk (976)")
    ax_a.barh(y, a2_p, h, color=_GOLD, label="Half-Gy 10 Gy/wk (9,475)")
    ax_a.barh(y - h, a3_p, h, color=_BLUE, label="Variable 6–15 Gy/wk (11,966)")
    for yi, p1 in zip(y, a1_p, strict=True):
        ax_a.text(p1 + 1.0, yi + h, f"{p1:.1f}%", va="center", fontsize=6.4, color=_ORANGE, fontweight="bold")  # noqa: E501
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([_SITE_SHORT[c] for c in _SITE_ORDER])
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Feasible schedules (%)")
    ax_a.set_xlim(0, 68)
    ax_a.set_title("A  Exhaustive Feasibility (153,742 total)")
    ax_a.legend(fontsize=6.5, frameon=False, loc="lower right")

    # Panel B: Binding OAR failure breakdown across infeasible schedules
    o_groups = [
        ("Spinal cord", _BLUE, ("spinal_cord",)),
        ("Larynx / Oesophagus", _ORANGE, ("larynx", "esophagus_acute_rt_alone_belderbos2005", "esophagus_acute_crt_huang2012")),  # noqa: E501
        ("Rectum", _PURPLE, ("rectum",)),
        ("Brainstem", _SLATE, ("brainstem",)),
        ("Parotid / Other", _SKY, ("parotid_contralateral", "femoral_head_worst")),
    ]
    left = np.zeros(len(_SITE_ORDER))
    for glbl, col, keys in o_groups:
        vals = np.array([
            sum(vt[cid]["binding_oar_failure_pct"].get(k, 0.0) for k in keys)
            for cid in _SITE_ORDER
        ])
        if np.any(vals > 0.0):
            ax_b.barh(y, vals, 0.56, left=left, color=col, label=glbl)
            for yi, val, l0 in zip(y, vals, left, strict=True):
                if val >= 14.0:
                    ax_b.text(l0 + val / 2, yi, f"{val:.0f}%", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")  # noqa: E501
            left += vals
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(["" for _ in _SITE_ORDER])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 102)
    ax_b.set_xlabel("Share of failing schedules (%)")
    ax_b.set_title("B  Binding Organ-at-Risk Failure Cause")
    ax_b.legend(fontsize=6.4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)  # noqa: E501

    # Panel C: Head-to-head HNSCC (standard) & Prostate winning vs failing patterns
    items = [
        ("HN: 4–2–2–1–1 (fail)", vt["1A_HNSCC_Pure"]["key_weekday_profiles"]["front_loaded_4_2_2_1_1"]["p_plus_indep"], _ORANGE, False),  # noqa: E501
        ("HN: 1–1–2–2–4 (fail)", vt["1A_HNSCC_Pure"]["key_weekday_profiles"]["back_loaded_1_1_2_2_4"]["p_plus_indep"], _ORANGE, False),  # noqa: E501
        ("HN: Uniform 2 Gy/d", led["winning_schedules"]["1A_HNSCC_Pure"]["s_std_baseline"]["p_plus_indep"], _SLATE, True),  # noqa: E501
        ("HN: OAR-sparing 23 fx", led["winning_schedules"]["1A_HNSCC_Pure"]["roles"]["track_a_oar_sparing"]["p_plus"], _GREEN, True),  # noqa: E501
        ("HN: Max-control 32 fx", led["winning_schedules"]["1A_HNSCC_Pure"]["roles"]["track_a_max_control"]["p_plus"], _BLUE, True),  # noqa: E501
        ("Pros: Uniform 2 Gy/d", led["winning_schedules"]["3_PROSTATE"]["s_std_baseline"]["p_plus_indep"], _SLATE, True),  # noqa: E501
        ("Pros: CHHiP 60 Gy/20 fx", vt["3_PROSTATE"]["block_b_clinical_standards"][0]["p_plus_indep"], _GOLD, True),  # noqa: E501
        ("Pros: 4–2–2–1–1 (fail)", vt["3_PROSTATE"]["key_weekday_profiles"]["front_loaded_4_2_2_1_1"]["p_plus_indep"], _ORANGE, False),  # noqa: E501
        ("Pros: OAR-sparing 19 fx", led["winning_schedules"]["3_PROSTATE"]["roles"]["track_a_oar_sparing"]["p_plus"], _GREEN, True),  # noqa: E501
        ("Pros: Max-ctrl. 14 fx", led["winning_schedules"]["3_PROSTATE"]["roles"]["track_a_max_control"]["p_plus"], _BLUE, True),  # noqa: E501
    ]
    yc = np.arange(len(items))
    bars = ax_c.barh(yc, [it[1] for it in items], 0.62, color=[it[2] for it in items])
    for bar, (_, val, _, feas) in zip(bars, items, strict=True):
        if not feas:
            bar.set_hatch("//")
            bar.set_edgecolor("white")
        ax_c.text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}" + ("" if feas else " (✗)"), va="center", fontsize=6.4)  # noqa: E501
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([it[0] for it in items], fontsize=6.9)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 1.02)
    ax_c.set_xlabel("Composite tumour-control / safety score (P+)")
    ax_c.set_title("C  Winning vs. Losing Regimens (✗ = OAR Fail)")

    fig.tight_layout()
    _save(fig, "fig2_winning_vs_losing_schedules")


def build_fig3(led: dict[str, Any]) -> None:
    """Figure 3: Day-by-day winning schedule calendars from l2_winning_schedules_calendars.csv."""
    cal = pd.read_csv(_RES / "l2_winning_schedules_calendars.csv")
    panels = [
        ("1A_HNSCC_Pure", "Head & Neck (Standard OARs)"),
        ("1B_HNSCC_Hybrid", "Head & Neck (+Dysphagia)"),
        ("2A_NSCLC_Belderbos_RT", "Lung NSCLC (RT Alone)"),
        ("3_PROSTATE", "Localized Prostate (α/β = 1.8 Gy)"),
    ]
    role_meta = [
        ("track_a_oar_sparing", "OAR-sparing modulated", _GREEN),
        ("track_a_max_control", "Max-control modulated", _BLUE),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(11.2, 8.6), sharex=False)
    for r_i, (cid, slbl) in enumerate(panels):
        for c_i, (rname, rlbl, col) in enumerate(role_meta):
            ax = axes[r_i, c_i]
            sub = cal[(cal["config_id"] == cid) & (cal["role"] == rname)].sort_values("start_h")
            meta = led["winning_schedules"][cid]["roles"][rname]
            days = sub["day"].to_numpy(dtype=float)
            doses = sub["dose_gy"].to_numpy(dtype=float)
            bar_colors = [_ORANGE if 6.0 <= d <= 10.0 else col for d in doses]
            ax.bar(days, doses, width=0.55, color=bar_colors, edgecolor="white", linewidth=0.3)
            std_d = 3.0 if cid == "3_PROSTATE" else 2.0
            ax.axhline(std_d, color=_SLATE, linestyle="--", linewidth=0.8, alpha=0.7)
            ax.set_ylim(0, max(7.5, float(doses.max()) * 1.28))
            ax.set_xlim(-0.8, max(float(days.max()) + 1.5, 16.0))
            if c_i == 0:
                ax.set_ylabel("Dose / fx (Gy)")
            if r_i == 3:
                ax.set_xlabel("Elapsed treatment day")
            imm_lbl = (
                f"EDIC {meta['immune_exposure']:.2f} Gy" if cid.startswith("2A")
                else (f"D_bld {meta['immune_exposure']:.2f} Gy" if cid.startswith("3_") else f"R_bld {meta['immune_exposure']:.2f}×")  # noqa: E501
            )
            ax.set_title(f"{slbl} — {rlbl}\n{meta['n_fx']} fx · {meta['total_dose_gy']:.1f} Gy · {meta['ott_days']:.1f} d · {imm_lbl}", fontsize=7.6)  # noqa: E501
            if meta["n_fx_6_10gy"] > 0:
                ax.text(0.98, 0.90, f"{meta['n_fx_6_10gy']} fx in 6–10 Gy\n(cGAS–STING)", transform=ax.transAxes, ha="right", va="top", fontsize=6.1, color=_ORANGE, fontweight="bold")  # noqa: E501
    fig.suptitle("Day-by-Day Modulated Schedules vs. Standard Uniform Dose (dashed line)", fontsize=10.5, fontweight="bold", y=1.005)  # noqa: E501
    fig.tight_layout()
    _save(fig, "fig3_winning_schedule_calendars")


def main() -> int:
    led = json.loads((_RES / "l2_manuscript_ledger.json").read_text(encoding="utf-8"))
    build_fig1()
    build_fig2(led)
    build_fig3(led)
    print(f"Built Figures 1-3 -> {_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
