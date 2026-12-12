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

from rfie.config import PREREG_LOCK_DIR, REPO_ROOT

_OKABE_ITO: tuple[str, ...] = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"
)
_CFG_ORDER: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_SHORT: dict[str, str] = {
    "1A_HNSCC_Pure": "1A HNSCC", "1B_HNSCC_Hybrid": "1B Hybrid",
    "2A_NSCLC_Belderbos_RT": "2A Belderbos", "2B_NSCLC_Huang_CRT": "2B Huang",
    "3_PROSTATE": "3 Prostate", "4_GBM": "4 GBM",
}


def _save_fig(fig: Figure, out_dir: Path, stem: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_svg, bbox_inches="tight")
    plt.close(fig)
    return [p_png.name, p_svg.name]


def _fig1_pareto(out_dir: Path, locked_a: dict[str, Any]) -> list[str]:
    t1 = pq.read_table(REPO_ROOT / "results" / "phase3" / "tier1_pareto_seeds.parquet",
                       columns=["site_config", "domain", "tcp_eot", "max_oar_ntcp", "ott_days"])
    t2 = pq.read_table(REPO_ROOT / "results" / "phase3" / "tier2_nsga3_pareto_fronts.parquet",
                       columns=["site_config", "domain", "tcp_eot", "max_oar_ntcp", "ott_days"])
    df1, df2 = t1.to_pandas(), t2.to_pandas()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for ax, cid in zip(axes.flat, _CFG_ORDER, strict=True):
        s1 = df1[(df1["site_config"] == cid) & (df1["domain"] == "primary_le_8Gy")]
        s2 = df2[(df2["site_config"] == cid) & (df2["domain"] == "primary_le_8Gy")]
        ax.scatter(s1["max_oar_ntcp"], s1["tcp_eot"], s=10, alpha=0.35, color="#56B4E9", label="Tier 1")  # noqa: E501
        sc = ax.scatter(s2["max_oar_ntcp"], s2["tcp_eot"], s=14, c=s2["ott_days"], cmap="viridis", alpha=0.8, label="Tier 2")  # noqa: E501
        lk = locked_a.get("2B_NSCLC_Huang_CRT__Moderate_Sparing" if cid == "2B_NSCLC_Huang_CRT" else cid, {})  # noqa: E501
        cs = lk.get("champion_schedule")
        if cs:
            ax.scatter([cs["max_oar_ntcp"]], [lk.get("e_setA_tcp_std", 0.0)], s=0)
            ax.axvline(cs["s_std_max_oar_ntcp"], color="#D55E00", ls="--", lw=1.0, label="S_std OAR")  # noqa: E501
        ax.set_title(_SHORT[cid], fontsize=10, fontweight="bold")
        ax.set_xlabel("Max OAR NTCP")
        ax.set_ylabel("TCP_EoT")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(loc="lower right", fontsize=8)
    fig.colorbar(sc, ax=axes[:, -1], label="OTT (days)", shrink=0.8)
    fig.suptitle("RFIE Primary (<=8 Gy/fx) Pareto Frontiers Across 6 Configurations", fontsize=12)
    return _save_fig(fig, out_dir, "fig1_pareto_frontiers")


def _fig2_mechanistic(out_dir: Path) -> list[str]:
    h2b_rows = list(csv.DictReader((PREREG_LOCK_DIR / "h2b_sensitivity_surface_108rows.csv").open(encoding="utf-8")))  # noqa: E501
    l3_rows = list(csv.DictReader((REPO_ROOT / "results" / "phase3" / "lens3_dynamic_isotcp_summary.csv").open(encoding="utf-8")))  # noqa: E501
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    shifts = [float(r["shift_pct"]) for r in h2b_rows]
    ax1.hist(shifts, bins=18, color=_OKABE_ITO[0], edgecolor="white", alpha=0.85)
    ax1.axvline(0.0, color="#D55E00", ls="--", lw=1.5)
    ax1.set_title("Lens 2 H2b Finite-Duration Crossover Surface (108 pts)", fontsize=10, fontweight="bold")  # noqa: E501
    ax1.set_xlabel("Repair-Rate Shift (%)")
    ax1.set_ylabel("Count")
    ax1.grid(alpha=0.25)

    cfgs = [_SHORT.get(r["config_id"], r["config_id"]) for r in l3_rows]
    d_pct = [float(r.get("dose_reduction_pct", 0.0)) for r in l3_rows]
    x = np.arange(len(cfgs))
    ax2.bar(x, d_pct, color=_OKABE_ITO[2], alpha=0.88)
    ax2.set_xticks(x, cfgs, rotation=25, ha="right", fontsize=8)
    ax2.set_title("Lens 3 Dynamic Iso-TCP Total-Dose Reduction", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Total Dose Reduction (%)")
    ax2.grid(axis="y", alpha=0.25)
    return _save_fig(fig, out_dir, "fig2_lens2_lens3_mechanistic")


def _fig3_phase4a(out_dir: Path, stack_s: dict[str, Any], setb: dict[str, Any]) -> list[str]:
    op_rows = list(csv.DictReader((REPO_ROOT / "results" / "phase4" / "phase4a_operating_point_sensitivity.csv").open(encoding="utf-8")))  # noqa: E501
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)

    mods = stack_s["bayesian_models"]["models"]
    m_names = list(mods.keys())
    elpd_c = [float(mods[m]["elpd_proto_c"]) for m in m_names]
    w_s = [float(mods[m]["stacking_weight"]) for m in m_names]
    x = np.arange(len(m_names))
    ax1.bar(x, elpd_c, color=_OKABE_ITO[0], alpha=0.85)
    ax1.set_xticks(x, m_names)
    ax1.set_title("Protocol C ELPD & Stacking Weights", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Mean OOF ELPD")
    for xi, yi, wi in zip(x, elpd_c, w_s, strict=True):
        ax1.text(xi, yi, f"w={wi:.2f}", ha="center", va="bottom", fontsize=8)

    keys = list(setb.keys())
    p_h1a = [float(setb[k].get("p_setB_h1a_union", 0.0)) for k in keys]
    p_tau = [float(setb[k].get("secondary_p_h1b_tau_only", 0.0)) for k in keys]
    y_i = np.arange(len(keys))
    ax2.barh(y_i - 0.18, p_h1a, height=0.35, color=_OKABE_ITO[2], label="P_SetB(H1a union)")
    ax2.barh(y_i + 0.18, p_tau, height=0.35, color=_OKABE_ITO[1], label="P_SetB(H1b tau-only)")
    ax2.axvline(0.95, color="#D55E00", ls="--", lw=1.2)
    ax2.set_yticks(y_i, [k.replace("_NSCLC_Huang_CRT", "") for k in keys], fontsize=7)
    ax2.set_title("Set B Posterior Confirmation", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7, loc="lower right")

    for idx_c, cid in enumerate(_CFG_ORDER):
        sub = [r for r in op_rows if r["config_id"] == cid and r["arm"] == "Arm_A"]
        ax3.plot([r["scenario"].replace("p_base=", "") for r in sub],
                 [float(r["e_delta_tcp_all_draws"]) for r in sub],
                 marker="o", color=_OKABE_ITO[idx_c], label=_SHORT[cid])
    ax3.set_title("Arm A Operating-Point ΔTCP", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Baseline TCP (p_base)")
    ax3.set_ylabel("E[ΔTCP]")
    ax3.legend(fontsize=7)
    ax3.grid(alpha=0.25)
    return _save_fig(fig, out_dir, "fig3_phase4a_calibration_h1")


def _fig4_phase4b(out_dir: Path, p4b: dict[str, Any], r50: dict[str, Any]) -> list[str]:
    sites = p4b["sites"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    cids = list(sites.keys())
    x = np.arange(len(cids))
    p_std = [float(sites[c]["hat_p_comp_std"]) for c in cids]
    p_mpc = [float(sites[c]["hat_p_comp_mpc"]) for c in cids]
    ax1.bar(x - 0.18, p_std, width=0.35, color=_OKABE_ITO[3], label="S_std")
    ax1.bar(x + 0.18, p_mpc, width=0.35, color=_OKABE_ITO[2], label="Causal MPC")
    ax1.axhline(0.10, color="#000000", ls=":", lw=1.0, label="Veto 10%")
    ax1.set_xticks(x, [_SHORT[c] for c in cids], rotation=25, ha="right", fontsize=8)
    ax1.set_title("H4 Composite Toxicity (S_std vs MPC)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)

    lp_iut = [float(sites[c]["iut"]["log10_p_iut"]) for c in cids]
    ax2.bar(x, lp_iut, color=_OKABE_ITO[0])
    ax2.axhline(np.log10(0.00625), color="#D55E00", ls="--", lw=1.2, label="Holm Step 1")
    ax2.set_xticks(x, [_SHORT[c] for c in cids], rotation=25, ha="right", fontsize=8)
    ax2.set_title("Unrounded log10(p_s^IUT)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)

    r50_pass = [float(r50[c]["iut_pass_frac"]) for c in cids]
    ax3.bar(x, r50_pass, color=_OKABE_ITO[4])
    ax3.set_xticks(x, [_SHORT[c] for c in cids], rotation=25, ha="right", fontsize=8)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_title("Secondary R=50 Outer Pass Fraction", fontsize=10, fontweight="bold")
    return _save_fig(fig, out_dir, "fig4_phase4b_h4_adaptive_mpc")


def _fig5_phase5(
    out_dir: Path, gs: dict[str, Any], nl: dict[str, Any], geo: dict[str, Any]
) -> list[str]:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)

    pnames = gs["parameters"]
    x = np.arange(len(pnames))
    s_i = gs["sites"]["1A_HNSCC_Pure"]["sobol_delta_p_plus"]["S_i"]
    s_ti = gs["sites"]["1A_HNSCC_Pure"]["sobol_delta_p_plus"]["S_Ti"]
    ax1.bar(x - 0.18, s_i, width=0.35, color=_OKABE_ITO[0], label="S_i (1st order)")
    ax1.bar(x + 0.18, s_ti, width=0.35, color=_OKABE_ITO[1], label="S_Ti (Total)")
    ax1.set_xticks(x, pnames, rotation=25, ha="right", fontsize=8)
    ax1.set_title("1A HNSCC Sobol Indices on ΔP+_indep", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8)

    l2 = nl["level2_heterogeneity_grid"]
    sub_l2 = [r for r in l2 if r["rho_pat"] == 0.25]
    sp_vals = sorted({r["sigma_pat"] for r in sub_l2})
    sl_vals = sorted({r["sigma_logit"] for r in sub_l2})
    mat = np.array([
        [next(r["prostate_mean_comp_ntcp"] for r in sub_l2 if r["sigma_pat"] == a and r["sigma_logit"] == b)  # noqa: E501
         for b in sl_vals] for a in sp_vals
    ])
    im = ax2.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(sl_vals)), [str(v) for v in sl_vals])
    ax2.set_yticks(range(len(sp_vals)), [str(v) for v in sp_vals])
    ax2.set_xlabel("sigma_logit")
    ax2.set_ylabel("sigma_pat")
    ax2.set_title("Level 2 Prostate NTCP Grid (rho_pat=0.25)", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax2)

    lql = nl["lql_high_dose_oar_audit"]
    pri_d = [float(lql[c].get("primary_le_8Gy", {}).get("max_abs_delta_ntcp", 0.0)) for c in _CFG_ORDER]  # noqa: E501
    exp_d = [float(lql[c].get("exploratory_gt_8Gy", {}).get("max_abs_delta_ntcp", 0.0)) for c in _CFG_ORDER]  # noqa: E501
    xc = np.arange(len(_CFG_ORDER))
    ax3.bar(xc - 0.18, pri_d, width=0.35, color=_OKABE_ITO[2], label="Primary <=8Gy")
    ax3.bar(xc + 0.18, exp_d, width=0.35, color=_OKABE_ITO[3], label="Exploratory >8Gy")
    ax3.set_xticks(xc, [_SHORT[c] for c in _CFG_ORDER], rotation=25, ha="right", fontsize=8)
    ax3.set_title("LQL vs LQ Max |ΔNTCP| by Dose Domain", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=8)

    indep = geo["independent_tier_b"]
    tb_c = list(indep.keys())
    xi = np.arange(len(tb_c))
    pp_s = [float(indep[c]["roles"]["S_std"]["mean_p_plus_indep"]) for c in tb_c]
    pp_a = [float(indep[c]["roles"]["best_h1a"]["mean_p_plus_indep"]) for c in tb_c]
    ax4.bar(xi - 0.18, pp_s, width=0.35, color=_OKABE_ITO[7], label="S_std")
    ax4.bar(xi + 0.18, pp_a, width=0.35, color=_OKABE_ITO[0], label="Locked best_h1a")
    ax4.set_xticks(xi, [_SHORT[c] for c in tb_c], rotation=20, ha="right", fontsize=8)
    ax4.set_title("Independent-Per-Organ Tier B Geometry E[P+]", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=8)
    return _save_fig(fig, out_dir, "fig5_phase5_sensitivity_suite")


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
        "fig4": _fig4_phase4b(out_fig_dir, p4b, r50),
        "fig5": _fig5_phase5(out_fig_dir, global_sens, ntcp_lql, geom_sens),
    }
