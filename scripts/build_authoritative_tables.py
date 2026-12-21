"""Build authoritative static CSV/Markdown tables from sealed b512ecc JSON/CSV outputs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from rfie.config import MANIFEST_DIR, REPO_ROOT

TABLES_DIR = REPO_ROOT / "manuscript" / "tables"
_BINARY_EXT = frozenset({".npz", ".parquet", ".png", ".zip", ".pt", ".npy"})


def _sha256(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix.lower() not in _BINARY_EXT:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _write_csv_and_md(stem: str, headers: list[str], rows: list[list[str]]) -> tuple[Path, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    p_csv = TABLES_DIR / f"{stem}.csv"
    p_md = TABLES_DIR / f"{stem}.md"
    with p_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    p_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p_csv, p_md


def _build_table1() -> tuple[list[str], list[list[str]]]:
    headers = ["Site", "Mode Scope", "OAR", "Model", "tau_O", "Outer Source (6+1+9)", "Source DOI"]
    rows: list[list[str]] = []
    with (MANIFEST_DIR / "clinical_ntcp_registry.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append([
                r["site_id"], r["mode_scope"], r["organ_id"], r["model_family"],
                r["hard_feasibility_threshold_tau"], r["outer_param_source"], r["source_doi"],
            ])
    return headers, rows


def _build_table2(
    rs: dict[str, Any], l3_rows: list[dict[str, str]], t1_aud: dict[str, Any]
) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Config", "NSGA-III Stop Gen", "Pareto Size", "Champ n_fx",
        "Champ max_d (Gy)", "Champ P+_indep", "Lens3 min lambda*", "Lens2 H2b Shift Range",
    ]
    t2 = rs["phase3_optimization"]["tier2_configs_summary"]
    mat = t1_aud["lens2_h2b"]["matrix_3x3"]
    shifts = [float(v["shift_pct"]) for pat in mat.values() for v in pat.values()]
    h2b_range = f"[{min(shifts):+.2f}%, {max(shifts):+.2f}%]"
    cfgs = [
        "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
        "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
    ]
    rows: list[list[str]] = []
    for cid in cfgs:
        n3 = t2[cid]["nsga3"]["primary_le_8Gy"]
        ch = n3["top_champion"]
        lams = [
            float(r["lambda_star"])
            for r in l3_rows
            if r["config_id"] == cid and r["is_feasible"] == "True"
        ]
        min_lam = f"{min(lams):.4f}" if lams else "N/A"
        sh_str = h2b_range if cid == "1A_HNSCC_Pure" else "Ref 3x3 HNSCC"
        rows.append([
            cid,
            str(n3["gens_run"]),
            str(n3["feasible_elite_count"]),
            str(ch["n_active"]),
            f"{float(ch['max_dose_gy']):.2f}",
            f"{float(ch['p_plus_indep']):.4f}",
            min_lam,
            sh_str,
        ])
    return headers, rows


def _build_table3(rs: dict[str, Any], l1_raw: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Config-Stratum", "Role", "N_B", "P(H1b)", "MCSE_H1b", "H1b OK",
        "P(H1a union)", "MCSE_H1a", "H1a OK", "E[dP+] (h1b_champ)",
        "E[dP+] (best_h1a)", "Lvl1 P(H1b best_h1a)",
    ]
    ver = rs["phase4a_calibration_and_h1"]["set_b_h1_verdicts"]
    l1_map: dict[str, float] = {}
    for row in l1_raw.get("results", []):
        if row.get("role") == "best_h1a":
            key = str(row["config_id"])
            if key == "2B_NSCLC_Huang_CRT":
                key = f"{key}__{row['stratum']}"
            l1_map[key] = float(row.get("p_h1b_level1", 0.0))
    rows: list[list[str]] = []
    for cid, v in ver.items():
        role = "Primary" if cid in (
            "1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"
        ) else "Exploratory"
        l1_val = l1_map.get(cid, 0.0)
        rows.append([
            cid,
            role,
            str(v.get("n_draws", 2400)),
            f"{float(v['p_setB_h1b']):.4f}",
            f"{float(v.get('mcse_h1b', 0.0)):.4f}",
            str(bool(v.get("h1b_confirmed", False))),
            f"{float(v['p_setB_h1a_union']):.4f}",
            f"{float(v.get('mcse_h1a_union', 0.0)):.4f}",
            str(bool(v.get("h1a_confirmed", False))),
            f"{float(v.get('e_setB_delta_p_plus_h1b_champion', 0.0)):+.4f}",
            f"{float(v.get('e_setB_delta_p_plus_best_h1a', 0.0)):+.4f}",
            f"{float(l1_val):.4f}",
        ])
    return headers, rows


def _build_table4(rs: dict[str, Any], p4b_raw: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Cohort", "V_site", "p_comp_std", "p_comp_mpc", "d_comp", "log10(p_IUT)",
        "I_veto", "Safety Holm", "Med dP+ vs S_std", "log10(p_W)", "p_wilcoxon",
        "Composite Efficacy Gate", "no_safe_action_rate", "residual_guard_breach_rate",
        "R=50 Pass",
    ]
    holm = rs["phase4b_h4_adaptive_mpc"]["holm"]
    r50 = rs["phase4b_h4_adaptive_mpc"].get("secondary_r50", {})
    sites = p4b_raw["sites"]
    rows: list[list[str]] = []
    for cid in (
        "1A_HNSCC_Pure",
        "2A_NSCLC_Belderbos_RT",
        "3_PROSTATE",
        "4_GBM",
        "1B_HNSCC_Hybrid",
        "2B_NSCLC_Huang_CRT",
    ):
        s = sites[cid]
        saf = holm["safety_confirmed_by_site"].get(cid, "Excluded")
        eff = (
            "Excluded (safety-only)"
            if cid == "4_GBM"
            else holm["efficacy_confirmed_by_site"].get(cid, "Excluded")
        )
        r50_s = r50.get(cid, {})
        r50_str = (
            f"{r50_s.get('iut_pass_at_00625_count', 0)}/{r50_s.get('r_outer', 50)}"
            if r50_s
            else "N/A"
        )
        rows.append([
            cid,
            str(s["v_patients"]),
            f"{float(s['hat_p_comp_std']):.4f}",
            f"{float(s['hat_p_comp_mpc']):.4f}",
            f"{float(s['hat_delta_comp']):+.4f}",
            str(s["iut"]["log10_p_iut_display"]),
            str(bool(s["iut_components"]["i_veto"])),
            str(saf),
            f"{float(s['median_delta_p_plus_vs_std']):+.4f}",
            f"{float(s['log10_p_wilcoxon_vs_std']):.2f}",
            f"{float(s.get('wilcoxon_p_vs_std', 0.0)):.3e}",
            str(eff),
            f"{float(s.get('no_safe_action_rate', s.get('fallback_rate', 0.0))):.4f}",
            f"{float(s.get('residual_guard_breach_rate', 0.0)):.4f}",
            r50_str,
        ])
    return headers, rows


def _build_table5(
    rs: dict[str, Any], csm: dict[str, Any]
) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Config",
        "n_boot",
        "Morris-Sobol rho",
        "Top Joint Sobol S_Ti (dP+)",
        "LQL max|dNTCP| <=8Gy",
        "LQL max|dNTCP| >8Gy",
        "W_95/5 (best_h1a)",
        "Indep Tier B E[P+] (best_h1a)",
    ]
    p5 = rs["phase5_sensitivity_and_viz"]
    sob = p5["global_sensitivity"]["sites"]
    nl = p5["ntcp_and_lql_audits"]
    lql = nl["lql_high_dose_oar_audit"]
    w95 = nl["w95_5_therapeutic_window"]
    geom = p5["geometry_sensitivity"]["independent_tier_b"]
    rows: list[list[str]] = []
    for cid in (
        "1A_HNSCC_Pure",
        "1B_HNSCC_Hybrid",
        "2A_NSCLC_Belderbos_RT",
        "2B_NSCLC_Huang_CRT",
        "3_PROSTATE",
        "4_GBM",
    ):
        top_s, nb_s, rho_s = "N/A (primary 4 sites only)", "N/A", "N/A"
        if cid in sob:
            params = p5["global_sensitivity"].get("joint_parameters", p5["global_sensitivity"]["parameters"])  # noqa: E501
            sti = sob[cid].get("sobol_joint_tumour_plus_oar", sob[cid]["sobol_delta_p_plus"])["S_Ti"]  # noqa: E501
            idx_max = max(range(len(sti)), key=lambda i: float(sti[i]))
            top_s = f"{params[idx_max]} ({float(sti[idx_max]):.3f})"
            nb_s = str(sob[cid].get("n_boot", 2000))
            rho_s = f"{float(sob[cid].get('morris_sobol_spearman_rho', 0.0)):.4f}"
        l_row = lql.get(cid, {})
        le8 = l_row.get("primary_le_8Gy", {}).get("max_abs_delta_ntcp_lkb_only")
        gt8 = l_row.get("exploratory_gt_8Gy", {}).get("max_abs_delta_ntcp_lkb_only")
        le8_s = f"{float(le8):.4f}" if le8 is not None else "N/A (logistic)"
        gt8_s = f"{float(gt8):.4f}" if gt8 is not None else "N/A (logistic)"
        w_b = w95.get(cid, {}).get("best_h1a", {})
        w_s = (
            f"{float(w_b['w95_5_ratio']):.4f}"
            if w_b.get("w95_5_ratio") is not None
            else str(w_b.get("status", "UNATTAINABLE"))
        )
        if cid in geom:
            g_s = f"{float(geom[cid]['roles']['best_h1a']['mean_p_plus_indep']):.4f}"
        else:
            b_val = csm["configs"][cid]["roles"]["best_h1a"]["e_setB_p_plus"]
            g_s = f"{float(b_val):.4f} (N=31 OpenKBP)"
        rows.append([cid, nb_s, rho_s, top_s, le8_s, gt8_s, w_s, g_s])
    return headers, rows


def _build_table6(tax_rows: list[dict[str, str]]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "Config", "Family", "N_Sched", "N_Feas", "Best Schedule",
        "n_fx", "Total Gy", "OTT (d)", "TCP_EoT", "Max OAR NTCP", "P+_indep", "R_blood",
    ]
    cfgs = (
        "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
        "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
    )
    rows: list[list[str]] = []
    for cid in cfgs:
        sub = [r for r in tax_rows if r["config"] == cid]
        fams = sorted({r["family"] for r in sub})
        for fam in fams:
            fs = [r for r in sub if r["family"] == fam]
            feas = [r for r in fs if r["oar_feasible"] == "True"]
            pool = feas if feas else fs
            best = max(pool, key=lambda x: float(x["p_plus_indep_baseline"] or 0.0))
            tcp = f"{float(best['tcp_eot_baseline']):.4f}" if best["tcp_eot_baseline"] else "N/A"
            ott = f"{float(best['ott_days']):.1f}" if best["ott_days"] else "Var"
            rb = f"{float(best['r_blood_vs_std']):.3f}" if best["r_blood_vs_std"] else "N/A"
            rows.append([
                cid, fam, str(len(fs)), str(len(feas)), best["schedule_name"],
                best["n_fx"], f"{float(best['total_dose_gy']):.2f}", ott, tcp,
                f"{float(best['max_oar_ntcp']):.4f}",
                f"{float(best['p_plus_indep_baseline']):.4f}", rb,
            ])
    return headers, rows


def main() -> int:
    p_rs = REPO_ROOT / "results" / "phase5" / "results_summary.json"
    p_csm = REPO_ROOT / "manuscript" / "green_journal" / "clinical_schedule_metrics.json"
    p_l3 = REPO_ROOT / "results" / "phase3" / "lens3_dynamic_isotcp_summary.csv"
    p_4b = REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json"
    p_t1 = REPO_ROOT / "audits" / "phase3_step1_tier1_audit.json"
    p_l1 = REPO_ROOT / "results" / "phase4" / "phase4a_level1_ntcp_sensitivity.json"
    p_tax = REPO_ROOT / "results" / "option_b" / "complete_schedule_taxonomy.csv"

    rs = json.loads(p_rs.read_text(encoding="utf-8"))
    csm = json.loads(p_csm.read_text(encoding="utf-8"))
    p4b_raw = json.loads(p_4b.read_text(encoding="utf-8"))
    t1_aud = json.loads(p_t1.read_text(encoding="utf-8"))
    l1_raw = json.loads(p_l1.read_text(encoding="utf-8"))
    with p_l3.open(encoding="utf-8") as fh:
        l3_rows = list(csv.DictReader(fh))
    with p_tax.open(encoding="utf-8") as fh:
        tax_rows = list(csv.DictReader(fh))

    specs = [
        ("table1_six_configurations_and_ntcp_registry", *_build_table1()),
        ("table2_phase3_lens1_lens2_lens3_summary", *_build_table2(rs, l3_rows, t1_aud)),
        ("table3_phase4a_calibration_and_h1_verdicts", *_build_table3(rs, l1_raw)),
        ("table4_phase4b_h4_adaptive_mpc_results", *_build_table4(rs, p4b_raw)),
        ("table5_phase5_sensitivity_audits", *_build_table5(rs, csm)),
        ("table6_option_b_taxonomy_summary", *_build_table6(tax_rows)),
    ]
    out_hashes: dict[str, str] = {}
    for stem, hdr, rws in specs:
        p_csv, p_md = _write_csv_and_md(stem, hdr, rws)
        out_hashes[p_csv.name] = _sha256(p_csv)
        out_hashes[p_md.name] = _sha256(p_md)

    man = {
        "source_artifacts_sha256": {
            "results_summary.json": _sha256(p_rs),
            "clinical_schedule_metrics.json": _sha256(p_csm),
            "lens3_dynamic_isotcp_summary.csv": _sha256(p_l3),
            "phase4b_h4_primary_safety_efficacy.json": _sha256(p_4b),
            "complete_schedule_taxonomy.csv": _sha256(p_tax),
        },
        "generated_tables_sha256": out_hashes,
    }
    (TABLES_DIR / "tables_manifest.json").write_text(
        json.dumps(man, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built {len(specs)} authoritative CSV/MD tables + tables_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
