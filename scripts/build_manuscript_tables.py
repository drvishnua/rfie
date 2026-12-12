"""Programmatically build Manuscript Tables 1-5 (Markdown + CSV) from verified artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from rfie.config import MANIFEST_DIR, PREREG_LOCK_DIR, REPO_ROOT


def _write_table(out_dir: Path, stem: str, headers: list[str], rows: list[list[Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_all_tables(out_dir: Path | None = None) -> list[str]:
    """Generate Tables 1-5 in manuscript/tables/ from committed Phase 1-5 files."""
    t_dir = out_dir or (REPO_ROOT / "manuscript" / "tables")
    rsum = json.loads((REPO_ROOT / "results" / "phase5" / "results_summary.json").read_text(encoding="utf-8"))  # noqa: E501

    # Table 1: Six configurations & 16-row NTCP registry
    ntcp_rows = list(csv.DictReader((MANIFEST_DIR / "clinical_ntcp_registry.csv").open(encoding="utf-8")))  # noqa: E501
    t1_rows = [
        [r["site_id"], r["mode_scope"], r["organ_id"], r["model_family"],
         r["hard_feasibility_threshold_tau"], r["outer_param_source"], r["source_doi"]]
        for r in ntcp_rows
    ]
    _write_table(
        t_dir, "table1_six_configurations_and_ntcp_registry",
        ["Site", "Mode Scope", "OAR", "Model", "tau_O", "Outer Source (6+1+9)", "Source DOI"],
        t1_rows,
    )

    # Table 2: Phase 3 Lens 1/2/3 summary
    t2_aud = json.loads((REPO_ROOT / "audits" / "phase3_step2_tier2_audit.json").read_text(encoding="utf-8"))  # noqa: E501
    t2_cfgs = t2_aud["nsga3"]
    h2b_rows = list(csv.DictReader((PREREG_LOCK_DIR / "h2b_sensitivity_surface_108rows.csv").open(encoding="utf-8")))  # noqa: E501
    l3_rows = list(csv.DictReader((REPO_ROOT / "results" / "phase3" / "lens3_dynamic_isotcp_summary.csv").open(encoding="utf-8")))  # noqa: E501
    h2b_min, h2b_max = min(float(x["shift_pct"]) for x in h2b_rows), max(float(x["shift_pct"]) for x in h2b_rows)  # noqa: E501
    t2_rows: list[list[Any]] = []
    for cid, meta in t2_cfgs.items():
        pri = meta.get("primary_le_8Gy", {})
        ch = pri.get("top_champion") or {}
        l3_c = [x for x in l3_rows if x["config_id"] == cid and x["operating_point"] == "nominal"]
        best_lam = min((float(x["lambda_star"]) for x in l3_c), default=1.0)
        t2_rows.append([
            cid, pri.get("gens_run"), pri.get("feasible_elite_count"),
            ch.get("n_active"), ch.get("max_dose_gy"),
            round(float(ch.get("p_plus_indep", 0.0)), 6),
            f"{best_lam:.4f}", f"[{h2b_min:.2f}%, {h2b_max:.2f}%]",
        ])
    _write_table(
        t_dir, "table2_phase3_lens1_lens2_lens3_summary",
        ["Config", "NSGA-III Stop Gen", "Pareto Size", "Champ n_fx", "Champ max_d (Gy)",
         "Champ P+_indep", "Lens3 min lambda*", "Lens2 H2b Shift Range"],
        t2_rows,
    )

    # Table 3: Phase 4A calibration & H1 verdicts
    setb = rsum["phase4a_calibration_and_h1"]["set_b_h1_verdicts"]
    lvl1 = {
        (x["config_id"], x["stratum"], x["role"]): x
        for x in json.loads((REPO_ROOT / "results" / "phase4" / "phase4a_level1_ntcp_sensitivity.json").read_text(encoding="utf-8"))["results"]  # noqa: E501
    }
    t3_rows: list[list[Any]] = []
    for k, r in setb.items():
        cid, st = r["config_id"], r["stratum"]
        l1_h1a = lvl1.get((cid, st, "best_h1a"), {})
        t3_rows.append([
            k, r["role"], r["n_setB_draws_used"],
            r["p_setB_h1b"], r["mcse_h1b"], r["h1b_confirmed"],
            r["secondary_p_h1b_tau_only"],
            r["p_setB_h1a_union"], r["mcse_h1a_union"], r["h1a_confirmed"],
            r["e_setB_delta_p_plus"], l1_h1a.get("p_h1b_level1", "N/A"),
        ])
    _write_table(
        t_dir, "table3_phase4a_calibration_and_h1_verdicts",
        ["Config-Stratum", "Role", "N_B", "P(H1b)", "MCSE_H1b", "H1b OK",
         "P(H1b tau-only)", "P(H1a union)", "MCSE_H1a", "H1a OK", "E[dP+]", "Lvl1 P(H1b best_h1a)"],
        t3_rows,
    )

    # Table 4: Phase 4B H4 Adaptive MPC results
    p4b = rsum["phase4b_h4_adaptive_mpc"]
    holm = p4b["holm"]
    r50 = p4b["secondary_r50"]
    t4_rows: list[list[Any]] = []
    for cid, s in p4b["sites"].items():
        t4_rows.append([
            cid, s["v_patients"], s["hat_p_comp_std"], s["hat_p_comp_mpc"], s["hat_delta_comp"],
            s["iut"]["log10_p_iut_display"], s["iut_components"]["i_veto"],
            holm["safety_confirmed_by_site"].get(cid, "Exploratory"),
            s["median_delta_p_plus_vs_std"], s["wilcoxon_p_vs_std"],
            holm["efficacy_confirmed_by_site"].get(cid, "Exploratory/Excluded"),
            r50[cid]["iut_pass_frac"],
        ])
    _write_table(
        t_dir, "table4_phase4b_h4_adaptive_mpc_results",
        ["Cohort", "V_site", "p_comp_std", "p_comp_mpc", "d_comp", "log10(p_IUT)",
         "I_veto", "Safety Holm", "Med dP+ vs S_std", "Wilcoxon p", "Efficacy Holm", "R=50 Pass"],
        t4_rows,
    )

    # Table 5: Phase 5 sensitivity audits
    gs = rsum["phase5_sensitivity_and_viz"]["global_sensitivity"]
    nl = rsum["phase5_sensitivity_and_viz"]["ntcp_and_lql_audits"]
    geo = rsum["phase5_sensitivity_and_viz"]["geometry_sensitivity"]
    pnames = gs["parameters"]
    t5_rows: list[list[Any]] = []
    for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
                "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"):
        top_sobol = "N/A"
        if cid in gs["sites"]:
            sti = gs["sites"][cid]["sobol_delta_p_plus"]["S_Ti"]
            idx_m = max(range(len(pnames)), key=lambda i: sti[i])
            top_sobol = f"{pnames[idx_m]} ({sti[idx_m]:.3f})"
        lql_p = nl["lql_high_dose_oar_audit"][cid].get("primary_le_8Gy", {}).get("max_abs_delta_ntcp", "N/A")  # noqa: E501
        lql_e = nl["lql_high_dose_oar_audit"][cid].get("exploratory_gt_8Gy", {}).get("max_abs_delta_ntcp", "N/A")  # noqa: E501
        w95 = nl["w95_5_therapeutic_window"][cid]["best_h1a"]
        ind_pp = geo["independent_tier_b"].get(cid, {}).get("roles", {}).get("best_h1a", {}).get("mean_p_plus_indep", "OpenKBP")  # noqa: E501
        t5_rows.append([
            cid, top_sobol, lql_p, lql_e, w95.get("w95_5_ratio") or w95["status"], ind_pp
        ])
    _write_table(
        t_dir, "table5_phase5_sensitivity_audits",
        ["Config", "Top Sobol S_Ti (dP+)", "LQL max|dNTCP| <=8Gy", "LQL max|dNTCP| >8Gy",
         "W_95/5 (best_h1a)", "Indep Tier B E[P+] (best_h1a)"],
        t5_rows,
    )
    return [p.name for p in sorted(t_dir.glob("*.md"))]


def main() -> int:
    files = build_all_tables()
    print("Generated tables:", files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
