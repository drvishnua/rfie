"""Programmatic publication-ready figures (300 dpi PNG + SVG, Okabe-Ito palette)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from rfie.config import PREREG_LOCK_DIR, REPO_ROOT
from rfie.physics.objectives_cuda import evaluate_config_cuda
from rfie.search.arm0_and_lens2 import OPENKBP_PRIMARY_PARQUET, load_openkbp_hnscc_cohort
from rfie.viz.publication_figures_part2 import (
    _CFG_ORDER,
    _OKABE_ITO,
    _SHORT,
    fig4_phase4b,
    fig5_phase5,
)

_S_STD_DOSE: dict[str, float] = {
    "1A_HNSCC_Pure": 70.0,
    "1B_HNSCC_Hybrid": 70.0,
    "2A_NSCLC_Belderbos_RT": 60.0,
    "2B_NSCLC_Huang_CRT": 60.0,
    "3_PROSTATE": 78.0,
    "4_GBM": 60.0,
}


def _save_fig(fig: Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_svg, bbox_inches="tight")
    plt.close(fig)
    return [p_png.name, p_svg.name]


def _lookup_schedule_xy(
    s1: Any, s2: Any, sched_id: str | None
) -> tuple[float, float, str | None] | None:
    if not sched_id:
        return None
    for df in (s1, s2):
        m = df[df["schedule_id"] == sched_id]
        if len(m) > 0:
            row = m.iloc[0]
            return float(row["max_oar_ntcp"]), float(row["tcp_eot"]), str(row["payload_json"])
    return None


def _eval_hnscc_n31_xy(cid: str, payload_json: str) -> tuple[float, float] | None:
    if not OPENKBP_PRIMARY_PARQUET.exists():
        return None
    import torch

    tbl = pq.read_table(OPENKBP_PRIMARY_PARQUET, columns=["s_std_all_oars_feasible"])
    idx31 = [i for i, f in enumerate(tbl["s_std_all_oars_feasible"].to_pylist()) if bool(f)]
    coh = load_openkbp_hnscc_cohort(OPENKBP_PRIMARY_PARQUET, device=torch.device("cpu"), dtype=torch.float64)  # noqa: E501
    dvhs_31 = {o: (coh.s_by_oar[o][idx31], coh.v_by_oar[o][idx31]) for o in coh.s_by_oar}
    p = json.loads(payload_json)
    d_arr = p.get("doses", p.get("d"))
    t_arr = p.get("t_start_h", p.get("t"))
    dr_arr = p.get("dose_rates", p.get("dr"))
    m_arr = p.get("mask", [True] * len(d_arr))
    res = evaluate_config_cuda(
        cid,
        torch.tensor([d_arr], dtype=torch.float64),
        torch.tensor([t_arr], dtype=torch.float64),
        torch.tensor([dr_arr], dtype=torch.float64),
        mask=torch.tensor([m_arr], dtype=torch.bool),
        custom_dvhs=dvhs_31,
    )
    max_oar = max(float(v.mean().item()) for v in res.ntcp_by_organ.values())
    return max_oar, float(res.tcp_eot.item())


def _fig1_pareto(out_dir: Path, locked_a: dict[str, Any]) -> list[str]:
    cols = ["schedule_id", "site_config", "domain", "tcp_eot", "max_oar_ntcp", "ott_days", "payload_json"]  # noqa: E501
    df1 = pq.read_table(REPO_ROOT / "results" / "phase3" / "tier1_pareto_seeds.parquet", columns=cols).to_pandas()  # noqa: E501
    df2 = pq.read_table(REPO_ROOT / "results" / "phase3" / "tier2_nsga3_pareto_fronts.parquet", columns=cols).to_pandas()  # noqa: E501
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8))
    fig.subplots_adjust(top=0.83, bottom=0.08, left=0.06, right=0.89, hspace=0.34, wspace=0.34)
    sc = None
    for ax, cid in zip(axes.flat, _CFG_ORDER, strict=True):
        s1 = df1[(df1["site_config"] == cid) & (df1["domain"] == "primary_le_8Gy")]
        s2 = df2[(df2["site_config"] == cid) & (df2["domain"] == "primary_le_8Gy")]
        ax.scatter(s1["max_oar_ntcp"], s1["tcp_eot"], s=10, alpha=0.35, color="#56B4E9")
        sc = ax.scatter(s2["max_oar_ntcp"], s2["tcp_eot"], s=14, c=s2["ott_days"], cmap="viridis", alpha=0.8)  # noqa: E501

        lk = locked_a.get("2B_NSCLC_Huang_CRT__Moderate_Sparing" if cid == "2B_NSCLC_Huang_CRT" else cid, {})  # noqa: E501
        cs = lk.get("champion_schedule")
        if cs:
            ax.axvline(cs["s_std_max_oar_ntcp"], color="#D55E00", ls="--", lw=1.1, zorder=4)
        h1b_lu = _lookup_schedule_xy(s1, s2, lk.get("h1b_champion_id"))
        if cs and h1b_lu is not None:
            ax.scatter([float(cs["max_oar_ntcp"])], [h1b_lu[1]], marker="*", s=240, color="#D55E00", edgecolor="white", linewidth=0.7, zorder=6)  # noqa: E501
        h1a_ids = lk.get("h1a_candidate_ids") or []
        h1a_id = h1a_ids[1] if len(h1a_ids) > 1 else (h1a_ids[0] if h1a_ids else None)
        h1a_lu = _lookup_schedule_xy(s1, s2, h1a_id)
        if h1a_lu is not None:
            hx, hy, h_pay = h1a_lu
            if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid") and len(s1[s1["schedule_id"] == h1a_id]) == 0 and h_pay:  # noqa: E501
                n31_xy = _eval_hnscc_n31_xy(cid, h_pay)
                if n31_xy is not None:
                    hx, hy = n31_xy
            ax.scatter([hx], [hy], marker="D", s=55, facecolor="#000000", edgecolor="white", linewidth=0.9, zorder=7)  # noqa: E501

        if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
            ax.text(0.97, 0.05, "Tier 1 <=0.08;\nTier 2 explores <=0.25", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7, bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.8, "ec": "#CCCCCC"})  # noqa: E501
        if cid == "4_GBM":
            ax.xaxis.set_major_locator(MaxNLocator(4))
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-2, 2))
            ax.xaxis.set_major_formatter(fmt)
        ax.set_title(_SHORT[cid], fontsize=10, fontweight="bold")
        ax.set_xlabel("Max OAR NTCP")
        ax.set_ylabel("TCP_EoT")
        ax.grid(alpha=0.25)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#56B4E9", markersize=6, label="Tier 1 (Seeds)"),  # noqa: E501
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#21918C", markersize=6, label="Tier 2 (NSGA-III)"),  # noqa: E501
        Line2D([0], [0], color="#D55E00", ls="--", lw=1.2, label="S_std OAR"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#D55E00", markeredgecolor="white", markersize=12, label="Locked h1b_champion"),  # noqa: E501
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#000000", markeredgecolor="white", markersize=7, label="Locked best_h1a"),  # noqa: E501
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.47, 0.942), ncol=5, fontsize=8.5, frameon=True)  # noqa: E501
    if sc is not None:
        cbar_ax = fig.add_axes((0.91, 0.10, 0.018, 0.72))
        fig.colorbar(sc, cax=cbar_ax, label="OTT (days)")
    fig.suptitle("RFIE Primary (<=8 Gy/fx) Pareto Frontiers Across 6 Configurations", fontsize=12, fontweight="bold", y=0.985)  # noqa: E501
    return _save_fig(fig, out_dir, "fig1_pareto_frontiers")


def _fig2_mechanistic(out_dir: Path) -> list[str]:
    h2b_rows = list(csv.DictReader((PREREG_LOCK_DIR / "h2b_sensitivity_surface_108rows.csv").open(encoding="utf-8")))  # noqa: E501
    l3_rows = list(csv.DictReader((REPO_ROOT / "results" / "phase3" / "lens3_dynamic_isotcp_summary.csv").open(encoding="utf-8")))  # noqa: E501
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9), constrained_layout=True)

    shifts = np.array([float(r["shift_pct"]) for r in h2b_rows], dtype=float)
    q25, med, q75 = np.percentile(shifts, [25.0, 50.0, 75.0])
    ax1.hist(shifts, bins=18, color=_OKABE_ITO[0], edgecolor="white", alpha=0.85)
    ax1.axvline(0.0, color="#D55E00", ls="--", lw=1.5, label="Zero shift")
    ax1.axvline(med, color="#000000", ls=":", lw=1.3, label=f"Median ({med:.1f}%)")
    ax1.text(0.97, 0.80, f"n = {len(shifts)} grid pts\nMedian: {med:.2f}%\nIQR: [{q25:.2f}%, {q75:.2f}%]",  # noqa: E501
             transform=ax1.transAxes, ha="right", va="top", fontsize=8,
             bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#CCCCCC", "alpha": 0.9})
    ax1.set_title("A. Lens 2 H2b Finite-Duration Crossover Surface", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Incomplete-Repair Crossover Shift vs Complete-Repair Limit (%)")
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.25)

    med_red, max_red = [], []
    for cid in _CFG_ORDER:
        reds = [
            100.0 * (_S_STD_DOSE[cid] - float(r["total_dose_gy"])) / _S_STD_DOSE[cid]
            for r in l3_rows if r["config_id"] == cid
        ]
        med_red.append(float(np.median(reds)))
        max_red.append(float(np.max(reds)))
    x = np.arange(len(_CFG_ORDER))
    b1 = ax2.bar(x - 0.18, med_red, width=0.35, color=_OKABE_ITO[2], alpha=0.9, label="Median")
    b2 = ax2.bar(x + 0.18, max_red, width=0.35, color=_OKABE_ITO[5], alpha=0.9, label="Max")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)  # noqa: E501
    ax2.set_xticks(x, [_SHORT[c] for c in _CFG_ORDER], rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0.0, max(max_red) * 1.18)
    ax2.set_title("B. Lens 3 Iso-TCP / Iso-Burden Dose Reduction (52/60 Sched-Feas; 60/60 OAR-Feas)", fontsize=9.2, fontweight="bold")  # noqa: E501
    ax2.set_ylabel("Total-Dose Reduction vs S_std (%)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)
    return _save_fig(fig, out_dir, "fig2_lens2_lens3_mechanistic")


def _fig3_phase4a(out_dir: Path, stack_s: dict[str, Any], setb: dict[str, Any]) -> list[str]:
    op_rows = list(csv.DictReader((REPO_ROOT / "results" / "phase4" / "phase4a_operating_point_sensitivity.csv").open(encoding="utf-8")))  # noqa: E501
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.9), constrained_layout=True)

    mods = stack_s["bayesian_models"]["models"]
    m_names = list(mods.keys())
    n_obs = float(stack_s["bayesian_models"].get("n_calibration_points_direct_sf", stack_s["bayesian_models"].get("direct_sf_count", 2853)))  # noqa: E501
    elpd_key = "elpd_proto_c_cluster" if "elpd_proto_c_cluster" in mods["LQ"] else "elpd_proto_c"
    elpd_lq = float(mods["LQ"][elpd_key])
    d_elpd = [n_obs * (float(mods[m][elpd_key]) - elpd_lq) for m in m_names]
    w_s = [float(mods[m]["stacking_weight"]) for m in m_names]
    x = np.arange(len(m_names))
    ax1.bar(x, d_elpd, color=[_OKABE_ITO[2] if w > 0.5 else _OKABE_ITO[0] for w in w_s], alpha=0.88)
    ax1.axhline(0.0, color="#333333", lw=0.9)
    ax1.set_xticks(x, m_names)
    ax1.set_ylim(min(min(d_elpd) * 1.25 - 4.0, -6.0), max(d_elpd) * 1.25 + 1.0)
    ax1.set_title("A. Protocol C Total ΔELPD vs LQ & Weights", fontsize=10, fontweight="bold")
    ax1.set_ylabel(f"Total ΔELPD vs LQ (N = {int(n_obs):,})")
    for xi, yi, wi in zip(x, d_elpd, w_s, strict=True):
        ax1.text(xi, yi + (0.6 if yi >= 0 else -0.6), f"w={wi:.2f}", ha="center", va="bottom" if yi >= 0 else "top", fontsize=8)  # noqa: E501
    ax1.grid(axis="y", alpha=0.25)

    keys = list(setb.keys())
    p_h1a = [float(setb[k].get("p_setB_h1a_union", 0.0)) for k in keys]
    p_tau = [float(setb[k].get("secondary_p_h1b_tau_only", 0.0)) for k in keys]
    y_i = np.arange(len(keys))
    ax2.barh(y_i - 0.18, p_h1a, height=0.35, color=_OKABE_ITO[2], label="P_SetB(H1a union)")
    ax2.barh(y_i + 0.18, p_tau, height=0.35, color=_OKABE_ITO[1], label="P_SetB(H1b tau-only)")
    ax2.axvline(0.95, color="#D55E00", ls="--", lw=1.2, label="0.95 threshold")
    ax2.set_yticks(y_i, [k.replace("_NSCLC_Huang_CRT", "") for k in keys], fontsize=7.5)
    ax2.set_xlim(0.0, 1.08)
    ax2.set_xlabel("Posterior Confirmation Probability")
    ax2.set_title("B. Set B Posterior Confirmation", fontsize=10, fontweight="bold", pad=38)
    ax2.legend(fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    ax2.text(0.02, -0.15, "Note: Confirmatory H1b strict non-worsening = 0.00 across all sites.",
             transform=ax2.transAxes, fontsize=7, color="#444444")
    ax2.grid(axis="x", alpha=0.25)

    for idx_c, cid in enumerate(_CFG_ORDER):
        sub = [r for r in op_rows if r["config_id"] == cid and r["arm"] == "Arm_A"]
        xs = [r["scenario"].replace("p_base=", "") for r in sub]
        ys = [float(r["e_delta_tcp_all_draws"]) for r in sub]
        clips = [float(r["f_clip"]) > 0.05 for r in sub]
        ax3.plot(xs, ys, color=_OKABE_ITO[idx_c], lw=1.6, label=_SHORT[cid])
        for x_pt, y_pt, is_clip in zip(xs, ys, clips, strict=True):
            ax3.plot([x_pt], [y_pt], marker="o", markersize=6,
                     markerfacecolor="white" if is_clip else _OKABE_ITO[idx_c],
                     markeredgecolor=_OKABE_ITO[idx_c], markeredgewidth=1.8, zorder=5)
    h3, l3 = ax3.get_legend_handles_labels()
    h3.append(Line2D([0], [0], marker="o", color="#444444", markerfacecolor="white", markeredgewidth=1.8, markersize=6, lw=0))  # noqa: E501
    l3.append("Hollow = clipping > 5%")
    ax3.set_title("C. Arm A Operating-Point ΔTCP", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Baseline TCP (p_base)")
    ax3.set_ylabel("E[ΔTCP]")
    ax3.legend(h3, l3, fontsize=7, loc="lower left")
    ax3.grid(alpha=0.25)
    return _save_fig(fig, out_dir, "fig3_phase4a_calibration_h1")


def generate_all_publication_figures(
    out_fig_dir: Path,
    global_sens: dict[str, Any],
    ntcp_lql: dict[str, Any],
    geom_sens: dict[str, Any],
) -> dict[str, list[str]]:
    """Generate all 5 PNG+SVG publication figures strictly from verified artifacts."""
    locked_a = json.loads((REPO_ROOT / "results" / "phase4" / "phase4a_locked_setA_candidates.json").read_text(encoding="utf-8"))  # noqa: E501
    stack_s = json.loads((REPO_ROOT / "results" / "phase4" / "phase4a_stacking_and_cv_summary.json").read_text(encoding="utf-8"))  # noqa: E501
    setb = json.loads((REPO_ROOT / "results" / "phase4" / "phase4a_h1b_h1a_setB_results.json").read_text(encoding="utf-8"))  # noqa: E501
    p4b = json.loads((REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json").read_text(encoding="utf-8"))  # noqa: E501
    r50 = json.loads((REPO_ROOT / "results" / "phase4" / "phase4b_h4_secondary_outer_r50.json").read_text(encoding="utf-8"))  # noqa: E501
    return {
        "fig1": _fig1_pareto(out_fig_dir, locked_a),
        "fig2": _fig2_mechanistic(out_fig_dir),
        "fig3": _fig3_phase4a(out_fig_dir, stack_s, setb),
        "fig4": fig4_phase4b(out_fig_dir, p4b, r50, _save_fig),
        "fig5": fig5_phase5(out_fig_dir, global_sens, ntcp_lql, geom_sens, _save_fig),
    }
