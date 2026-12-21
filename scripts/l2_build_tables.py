# ruff: noqa: RUF001
"""Build authoritative Green Journal Tables 1-4 & Supp S1-S2 from frozen Level 2 ledger."""

from __future__ import annotations

import csv
import json
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from rfie.config import REPO_ROOT

_RES = REPO_ROOT / "results" / "level2"
_OUT = REPO_ROOT / "manuscript" / "green_journal_l2" / "tables"

_CLIN_LABEL = {
    "1A_HNSCC_Pure": "Head & neck (standard organs)",
    "1B_HNSCC_Hybrid": "Head & neck (dysphagia-constrained, expl.)",
    "2A_NSCLC_Belderbos_RT": "Lung NSCLC (radiotherapy alone)",
    "2B_NSCLC_Huang_CRT": "Lung NSCLC (concurrent CRT, expl.)",
    "3_PROSTATE": "Localized prostate",
    "4_GBM": "Glioblastoma (safety-primary, expl.)",
}
_SITE_ORDER = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_ORGAN_LABEL = {
    "spinal_cord": "Spinal cord", "brainstem": "Brainstem",
    "parotid_contralateral": "Contralateral parotid", "larynx": "Larynx",
    "swallowing_spcm_sgl": "Swallowing (SPCM/SGL)",
    "normal_lungs": "Lungs (minus GTV)",
    "esophagus_acute_rt_alone_belderbos2005": "Oesophagus (RT alone)",
    "esophagus_acute_crt_huang2012": "Oesophagus (concurrent CRT)",
    "pericardium": "Pericardium", "rectum": "Rectum",
    "urinary_bladder": "Urinary bladder", "femoral_head_worst": "Femoral head (worst)",
    "optic_pathway": "Optic pathway", "normal_brain": "Normal brain",
}


def _write_csv_md(stem: str, headers: list[str], rows: list[list[str]]) -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    with (_OUT / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    md = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    md.extend("| " + " | ".join(r) + " |" for r in rows)
    (_OUT / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p == 0.0 or p < 1e-300:
        return "< 1 × 10⁻³⁰⁰"
    if p < 0.001:
        exp = int(f"{p:.2e}".split("e")[1])
        mant = float(f"{p:.2e}".split("e")[0])
        return f"{mant:.2f} × 10^{exp}"
    return f"{p:.4f}"


def _build_table1() -> None:
    reg = pd.read_csv(REPO_ROOT / "manifests" / "clinical_ntcp_registry.csv")
    tk = pd.read_csv(REPO_ROOT / "manifests" / "tumor_kinetics_priors.csv")
    tk_map = {str(r["param_id"]): r for _, r in tk.iterrows()}
    site_kin = [
        ("Head & neck (n = 31 primary; 167 sens.)", "HNSCC", "OpenKBP synthetic CT"),
        ("Lung NSCLC (n = 96 RT; 91 CRT)", "NSCLC", "MSKCC PortPy.AI CT"),
        ("Localized prostate (n = 115)", "PROSTATE", "MSKCC PortPy.AI CT"),
        ("Glioblastoma (synthetic, 3 tiers)", "GBM", "Synthetic 3-tier DVH"),
    ]
    hdr_a = ["Tumour site & cohort", "Anatomy source", "α/β (Gy)", "α_S (Gy⁻¹)", "T_k (d)", "T_eff (d)", "Key citations"]  # noqa: E501
    rows_a = []
    cites = {
        "HNSCC": "Withers 1988; Fowler 2010",
        "NSCLC": "Fowler & Chappell 2000; Mehta 2001",
        "PROSTATE": "Brenner & Hall 1999; Miralbell 2012",
        "GBM": "Qi 2006; Stupp 2005",
    }
    for lbl, sk, src in site_kin:
        rows_a.append([
            lbl, src,
            f"{float(tk_map[f'{sk}_rho_T']['nominal_anchor_value']):.1f}",
            f"{float(tk_map[f'{sk}_alpha_S']['nominal_anchor_value']):.2f}",
            f"{float(tk_map[f'{sk}_T_k']['nominal_anchor_value']) / 24.0:.0f}",
            f"{float(tk_map[f'{sk}_T_eff']['nominal_anchor_value']) / 24.0:.1f}",
            cites[sk],
        ])
    _write_csv_md("table1a_tumour_kinetics", hdr_a, rows_a)

    hdr_b = ["Site", "Organ at risk", "Model", "TD50 (Gy) / Intercept", "m / β₁", "n / β₂", "α/β (Gy)", "Ceiling τ", "Source"]  # noqa: E501
    rows_b = []
    for _, r in reg.iterrows():
        oid = str(r["organ_id"])
        mf = str(r["model_family"])
        p0 = f"{float(r['TD50_Gy']):.1f}" if pd.notna(r["TD50_Gy"]) else f"{float(r['logistic_intercept']):.2f}"  # noqa: E501
        p1 = f"{float(r['m_val']):.2f}" if pd.notna(r["m_val"]) else f"{float(r['logistic_beta1']):.4f}"  # noqa: E501
        p2 = f"{float(r['n_val']):.2f}" if pd.notna(r["n_val"]) else f"{float(r['logistic_beta2']):.4f}"  # noqa: E501
        ab = f"{float(r['alpha_beta_Gy']):.1f}" if pd.notna(r["alpha_beta_Gy"]) else "—"
        tau = float(r["hard_feasibility_threshold_tau"])
        cit = str(r["source_citation"]).split(";")[0][:36]
        rows_b.append([
            str(r["site_id"]), _ORGAN_LABEL.get(oid, oid), mf, p0, p1, p2, ab,
            f"{tau * 100:.0f}%", cit,
        ])
    _write_csv_md("table1_oar_models", hdr_b, rows_b)


def _build_table2(led: dict[str, Any]) -> None:
    hdr = [
        "Clinical configuration", "Regimen role", "Fractions / Total (Gy) / Time (d)",
        "TCP", "Max OAR NTCP", "P+", "Immune metric", "Posterior strict NW / Dom. (ΔP+)",
        "cGAS / Trex1",
    ]
    rows: list[list[str]] = []
    p4a = led["phase4a_calibration_summary"]["set_b_role_evaluations"]
    for cid in _SITE_ORDER:
        vt = led["vault_taxonomy"][cid]
        w = led["winning_schedules"][cid]
        sb = w["s_std_baseline"]
        a1k = next(k for k in vt if k.startswith("block_a1_") and k.endswith("_unique_profiles"))
        a1 = vt[a1k]
        top_bind = max(vt["binding_oar_failure_pct"].items(), key=lambda kv: kv[1])
        rows.append([
            _CLIN_LABEL[cid],
            f"Standard uniform; 10 Gy/wk pass {a1['feasible_count']}/{a1['n_profiles']} ({a1['pct_feasible']:.1f}%)",  # noqa: E501
            "Uniform 2–3 Gy/d",
            f"{sb['tcp_eot']:.3f}", f"{sb['max_oar_ntcp']:.3f}", f"{sb['p_plus_indep']:.3f}",
            f"{sb['immune_exposure']:.2f}", f"Bind: {_ORGAN_LABEL.get(top_bind[0], top_bind[0])} ({top_bind[1]:.1f}%)",  # noqa: E501
            "0 / 0",
        ])
        for rn, lbl in (
            ("track_a_oar_sparing", "OAR-sparing modulated"),
            ("track_a_max_control", "Max-control modulated"),
            ("track_a_immune_sparing", "Immune-sparing modulated"),
            ("track_b_g2m_champion", "Cell-cycle co-optimized"),
        ):
            r = w["roles"].get(rn)
            if r is None:
                continue
            ev = p4a.get(cid, {}).get(rn, {})
            sb_s = (
                f"{ev['p_h1b_strict_nw'] * 100:.1f}% / {ev['p_h1a_dominance'] * 100:.1f}% ({ev['e_delta_p_plus']:+.3f})"  # noqa: E501
                if ev else "—"
            )
            imm_u = " Gy" if cid.startswith(("2A", "2B", "3_")) else "×"
            tcp_s = f"{r['tcp_base']:.3f}→{r['tcp_eff']:.3f}" if rn == "track_b_g2m_champion" else f"{r['tcp_base']:.3f}"  # noqa: E501
            rows.append([
                "", lbl, f"{r['n_fx']} fx / {r['total_dose_gy']:.1f} Gy / {r['ott_days']:.1f} d",
                tcp_s, f"{r['max_oar_ntcp']:.3f}", f"{r['p_plus']:.3f}",
                f"{r['immune_exposure']:.2f}{imm_u}", sb_s,
                f"{r['n_fx_6_10gy']} / {r['n_fx_gt_12gy']}",
            ])
    _write_csv_md("table2_winning_vs_losing", hdr, rows)


def _build_table3(led: dict[str, Any]) -> None:
    hdr = [
        "Clinical configuration", "Virtual patients", "Std → Adaptive tox. (%)",
        "Safety Holm (log₁₀ p)", "Median ΔP+ (Wilcoxon p)", "Efficacy Holm",
        "Protective de-esc. (%)", "Breach / Halts", "Immune shift (EDIC > 4 Gy or D_blood)",
    ]
    holm = led["phase4b_mpc_summary"]["holm"]
    rows: list[list[str]] = []
    for cid in _SITE_ORDER:
        s = led["phase4b_mpc_summary"]["sites"][cid]
        saf = (
            "Pass" if holm["safety_confirmed_by_site"].get(cid)
            else ("Veto (>10%)" if cid.startswith("2B") else "Expl. safe")
        )
        eff = (
            "Pass" if holm["efficacy_confirmed_by_site"].get(cid)
            else ("Safety-only" if cid.startswith("4_") else "Expl.")
        )
        lp = s["iut"].get("log10_p_iut") if isinstance(s.get("iut"), dict) else None
        lp_s = f"{lp:.2f}" if lp is not None else "—"
        if s.get("pct_edic_std_gt_4gy") is not None:
            imm_s = f"{s['pct_edic_std_gt_4gy']:.1f}% → {s['pct_edic_mpc_gt_4gy']:.1f}% ({s['edic_guard_reject_count']} rej.)"  # noqa: E501
        elif s.get("d_blood_std_median_gy") is not None:
            imm_s = f"{s['d_blood_std_median_gy']:.2f} → {s['d_blood_mpc_median_gy']:.2f} Gy"
        else:
            imm_s = "—"
        v_s = f"{s['v_patients']:,}" + (" (req. 5,357)" if cid.startswith("1B") else "")
        rows.append([
            _CLIN_LABEL[cid], v_s,
            f"{s['hat_p_comp_std'] * 100:.2f}% → {s['hat_p_comp_mpc'] * 100:.2f}%",
            f"{saf} ({lp_s})",
            f"{s['median_delta_p_plus_vs_std']:+.4f} ({_fmt_p(s['wilcoxon_p_vs_std'])})",
            eff, f"{s['no_safe_action_rate'] * 100:.1f}%",
            f"{s['residual_guard_breach_rate'] * 100:.1f}% / {s['no_sched_feas_halt_count']}",
            imm_s,
        ])
    _write_csv_md("table3_adaptive_outcomes", hdr, rows)


def _build_table4(led: dict[str, Any]) -> None:
    p4a = led["phase4a_calibration_summary"]
    sw = p4a["stacking_weights"]
    hdr_a = ["Validation axis", "LQ weight", "LQL weight", "USC weight", "IndRep weight"]
    rows_a = [
        [lbl, f"{sw[k]['LQ']:.4f}", f"{sw[k]['LQL']:.4f}", f"{sw[k]['USC']:.4f}", f"{sw[k]['IndRep']:.4f}"]  # noqa: E501
        for k, lbl in (
            ("protocol_a_chronological", "Chronological (≤ 2013 vs. 2014–2021)"),
            ("protocol_c_experiment_clustered", "Experiment-clustered 5-fold"),
            ("cell_line_5fold", "Cell-line grouped 5-fold (341 groups)"),
        )
    ]
    _write_csv_md("table4a_model_stacking", hdr_a, rows_a)

    plbl = {
        "alpha_s": "α_S", "rho_t": "α/β", "n0_clon": "N₀", "t_k": "T_k",
        "t_eff": "T_eff", "t_half_t": "T₁/₂,T", "f_h0": "f_H0", "oer_alpha": "OER_α",
        "oar_td50_mult": "OAR TD50", "oar_thalf_mult": "OAR T₁/₂",
    }
    p5 = led["phase5_sensitivity_summary"]
    hdr_b = ["Clinical configuration", "Top-3 Sobol S_Ti (Morris μ*)", "Spearman ρ", "LQL max |ΔNTCP|", "TCP: 60 → 1,440 Gy/h"]  # noqa: E501
    rows_b = []
    for cid in _SITE_ORDER:
        ld = p5["lql_dose_rate_edic_audit"][cid]
        dr = ld["dose_rate_sensitivity"]
        sd = p5["global_sensitivity_joint_8plus2"].get(cid)
        t3 = "; ".join(f"{plbl.get(x['param'], x['param'])} {x['S_Ti']:.3f} ({x['morris_mu_star']:.3f})" for x in sd["top3_drivers"]) if sd else "—"  # noqa: E501
        rho = f"{sd['morris_sobol_spearman_rho']:.3f}" if sd else "—"
        rows_b.append([
            _CLIN_LABEL[cid], t3, rho,
            f"{ld['max_abs_delta_ntcp_lql_vs_lq'] * 100:.2f}%",
            f"{dr['60_gy_h']['tcp_eot']:.4f} → {dr['1440_gy_h']['tcp_eot']:.4f}",
        ])
    _write_csv_md("table4_sensitivity_guardrails", hdr_b, rows_b)


def _build_supp_tables() -> None:
    tax = pd.read_csv(_RES / "l2_exhaustive_weekday_taxonomy.csv")
    cal = pd.read_csv(_RES / "l2_winning_schedules_calendars.csv")
    tax_rows = [[str(v) for v in r] for r in tax.values.tolist()]
    _write_csv_md("supp_table_s1_taxonomy", list(tax.columns), tax_rows)
    cal_rows = [[str(v) for v in r] for r in cal.values.tolist()]
    _write_csv_md("supp_table_s2_calendars", list(cal.columns), cal_rows)


def main() -> int:
    led = json.loads((_RES / "l2_manuscript_ledger.json").read_text(encoding="utf-8"))
    _build_table1()
    _build_table2(led)
    _build_table3(led)
    _build_table4(led)
    _build_supp_tables()
    print(f"Built all Green Journal tables -> {_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
