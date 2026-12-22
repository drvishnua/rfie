# ruff: noqa: RUF001
"""Build v2.0.1 Green Journal tables: 2 compact Main Tables + 5 complete Supp Tables."""

from __future__ import annotations

import csv
import json
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from rfie.config import REPO_ROOT

_RES = REPO_ROOT / "results" / "level2"
_AUD = REPO_ROOT / "audits" / "level2"
_OUT = REPO_ROOT / "manuscript" / "green_journal_l2" / "tables"

_SITE_ORDER = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_CLIN_LBL = {
    "1A_HNSCC_Pure": "Head & neck (standard OARs; n=31)",
    "1B_HNSCC_Hybrid": "Head & neck (dysphagia; n=31, expl.)",
    "2A_NSCLC_Belderbos_RT": "NSCLC RT alone (n=96 real CT)",
    "2B_NSCLC_Huang_CRT": "NSCLC conc. CRT (n=91 subset, expl.)",
    "3_PROSTATE": "Localized prostate (n=115 real CT)",
    "4_GBM": "Glioblastoma (3 syn. tiers, expl.)",
}
_ORG_LBL = {
    "spinal_cord": "Spinal cord", "brainstem": "Brainstem",
    "parotid_contralateral": "Contralateral parotid", "larynx": "Larynx",
    "swallowing_spcm_sgl": "Swallowing (SPCM/SGL)", "normal_lungs": "Lungs (minus GTV)",
    "esophagus_acute_rt_alone_belderbos2005": "Oesophagus (RT alone)",
    "esophagus_acute_crt_huang2012": "Oesophagus (conc. CRT)",
    "pericardium": "Pericardium", "rectum": "Rectum",
    "urinary_bladder": "Urinary bladder", "femoral_head_worst": "Femoral head (worst)",
    "optic_pathway": "Optic pathway", "normal_brain": "Normal brain",
}
_PARAM_LBL = {
    "alpha_s": "α_S", "rho_t": "α/β", "n0_clon": "N₀", "t_k": "T_k",
    "t_eff": "T_eff", "t_half_t": "T₁/₂,T", "f_h0": "f_H0", "oer_alpha": "OER_α",
    "oar_td50_mult": "OAR TD50", "oar_thalf_mult": "OAR T₁/₂",
}


def _write_csv_md(stem: str, headers: list[str], rows: list[list[str]]) -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    with (_OUT / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    md = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    md.extend("| " + " | ".join(r) + " |" for r in rows)
    (_OUT / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p == 0.0 or p < 1e-300:
        return "< 1 × 10⁻³⁰⁰"
    if p < 0.001:
        mant, exp = f"{p:.2e}".split("e")
        return f"{float(mant):.2f} × 10^{int(exp)}"
    return f"{p:.4f}"


def _build_main_table1(led: dict[str, Any]) -> None:
    hdr = [
        "Cohort (α/β; T_k)", "Regimen / benchmark", "Schedule (fx / Gy / d)",
        "TCP / Max NTCP", "Composite score (P+_indep)*",
        "Blood-dose surrogates (EDIC / D_blood / R)",
        "Posterior non-worsening / dominance (ΔP+)", "cGAS / Trex1",
    ]
    rows: list[list[str]] = []
    p4a = led["phase4a_calibration_summary"]["set_b_role_evaluations"]
    kin_tag = {
        "1A_HNSCC_Pure": "10 Gy; 28 d", "1B_HNSCC_Hybrid": "10 Gy; 28 d",
        "2A_NSCLC_Belderbos_RT": "10 Gy; 21 d", "2B_NSCLC_Huang_CRT": "10 Gy; 21 d",
        "3_PROSTATE": "1.8 Gy; 42 d", "4_GBM": "8 Gy; 14 d",
    }
    for cid in _SITE_ORDER:
        vt, w = led["vault_taxonomy"][cid], led["winning_schedules"][cid]
        sb = w["s_std_baseline"]
        a1k = next(k for k in vt if k.startswith("block_a1_") and k.endswith("_unique_profiles"))
        a1 = vt[a1k]
        top_b = max(vt["binding_oar_failure_pct"].items(), key=lambda kv: kv[1])
        rows.append([
            f"{_CLIN_LBL[cid]} ({kin_tag[cid]})",
            f"Uniform; 10 Gy/wk {a1['feasible_count']}/{a1['n_profiles']} ({a1['pct_feasible']:.1f}%)",  # noqa: E501
            "Uniform 2 Gy/d",
            f"{sb['tcp_eot']:.3f} / {sb['max_oar_ntcp']:.3f}", f"{sb['p_plus_indep']:.3f}",
            f"{sb['immune_exposure']:.2f}",
            f"Bind: {_ORG_LBL.get(top_b[0], top_b[0])} ({top_b[1]:.1f}%)", "0 / 0",
        ])
        if cid == "1A_HNSCC_Pure":
            for nm, lbl in (("DAHANCA_6fx", "DAHANCA 6 fx/wk"), ("DAHANCA_5fx", "DAHANCA 5 fx/wk")):
                hits = [x for x in vt["block_b_clinical_standards"] if x["name"] == nm]
                if hits:
                    d = hits[0]
                    rows.append([
                        "", lbl, f"{d['n_fx']} / {d['total_dose_gy']:.1f} / {d['ott_days']:.1f}",
                        f"{d['tcp_eot']:.3f} / {d['max_oar_ntcp']:.3f}", f"{d['p_plus_indep']:.3f}",
                        f"{d['immune_exposure']:.2f}×", "Feasible benchmark", "0 / 0",
                    ])
        for rn, lbl in (
            ("track_a_oar_sparing", "OAR-sparing mod."),
            ("track_a_max_control", "Max-control mod."),
            ("track_a_immune_sparing", "EDIC-sparing mod."),
            ("track_b_g2m_champion", "Cell-cycle co-opt."),
        ):
            r = w["roles"].get(rn)
            if r is None:
                continue
            ev = p4a.get(cid, {}).get(rn, {})
            ev_s = f"{ev['p_h1b_strict_nw'] * 100:.1f}% / {ev['p_h1a_dominance'] * 100:.1f}% ({ev['e_delta_p_plus']:+.3f})" if ev else "—"  # noqa: E501
            u = " Gy" if cid.startswith(("2A", "2B", "3_")) else "×"
            ts = f"{r['tcp_base']:.3f}→{r['tcp_eff']:.3f}" if rn == "track_b_g2m_champion" else f"{r['tcp_base']:.3f}"  # noqa: E501
            rows.append([
                "", lbl, f"{r['n_fx']} / {r['total_dose_gy']:.1f} / {r['ott_days']:.1f}",
                f"{ts} / {r['max_oar_ntcp']:.3f}", f"{r['p_plus']:.3f}",
                f"{r['immune_exposure']:.2f}{u}", ev_s, f"{r['n_fx_6_10gy']} / {r['n_fx_gt_12gy']}",
            ])
    _write_csv_md("table1_cohort_and_winners", hdr, rows)


def _build_main_table2(led: dict[str, Any]) -> None:
    hdr = [
        "Cohort (unique N / virtual V)",
        "Primary anatomy med. ΔP+_indep [95% CI]",
        "Primary anatomy mean Δcomp [95% CI]",
        "Primary Holm p_adj (Safety / Benefit); Sign & Perm. p",
        "Secondary virtual-patient (tox. Std→Adap.; Holm)",
        "De-escalation (cap-unmet) / EDIC halts / Worsening breaches",
        "Dose-surrogate shift (EDIC >4 Gy / D_blood)",
    ]
    anat_h = led["phase4b_mpc_summary"]["anatomy_clustered_holm"]
    vp_h = led["phase4b_mpc_summary"]["simulation_conditional_vp_holm"]
    rows: list[list[str]] = []
    for cid in _SITE_ORDER:
        s = led["phase4b_mpc_summary"]["sites"][cid]
        ai = s["anatomy_clustered_inference"]
        if cid in anat_h["primary_sites"]:
            ps_a = _fmt_p(anat_h["safety_holm_adj_p_by_site"][cid])
            pe_a = _fmt_p(anat_h["efficacy_holm_adj_p_by_site"][cid])
            saf_a = "Pass" if anat_h["safety_confirmed_by_site"][cid] else "Fail"
            eff_a = "Pass" if anat_h["efficacy_confirmed_by_site"][cid] else "Fail"
            sg_p = _fmt_p(ai.get("delta_p_plus_sign_test_p"))
            pm_p = _fmt_p(ai.get("delta_p_plus_permutation_p"))
            holm_a = f"{ps_a} ({saf_a}) / {pe_a} ({eff_a}); Sign ΔP+ {sg_p}, Perm {pm_p}"
        elif not ai.get("anatomy_cluster_testable", True):
            holm_a = f"Not cluster-testable (N = {ai['n_unique_anatomies']})"
        elif cid.startswith("1B"):
            holm_a = f"Expl. (raw p_saf={_fmt_p(ai['p_safety_iut_anatomy'])})"
        else:
            holm_a = "Expl. (veto >10% cap)"
        vp_saf = "Pass" if vp_h["safety_confirmed_by_site"].get(cid) else ("Veto" if cid.startswith("2B") else "Expl.")  # noqa: E501
        vp_eff = "Pass" if vp_h["efficacy_confirmed_by_site"].get(cid) else ("Saf.-only" if cid.startswith("4_") else "Expl.")  # noqa: E501
        if s.get("pct_edic_std_gt_4gy") is not None:
            im_s = f"{s['pct_edic_std_gt_4gy']:.2f}%→{s['pct_edic_mpc_gt_4gy']:.2f}% ({s['edic_guard_reject_count']} rej.)"  # noqa: E501
        elif s.get("d_blood_std_median_gy") is not None:
            im_s = f"{s['d_blood_std_median_gy']:.3f}→{s['d_blood_mpc_median_gy']:.3f} Gy"
        else:
            im_s = "—"
        rows.append([
            f"{_CLIN_LBL[cid]} (V={s['v_patients']:,})",
            f"{ai['median_delta_p_plus']:+.4f} [{ai['median_delta_p_plus_ci95'][0]:+.3f}, {ai['median_delta_p_plus_ci95'][1]:+.3f}]",  # noqa: E501
            f"{ai['mean_delta_comp']:+.4f} [{ai['delta_comp_ci95'][0]:+.4f}, {ai['delta_comp_ci95'][1]:+.4f}]",  # noqa: E501
            holm_a,
            f"{s['hat_p_comp_std'] * 100:.2f}%→{s['hat_p_comp_mpc'] * 100:.2f}% (S:{vp_saf}/E:{vp_eff})",  # noqa: E501
            f"{s['no_safe_action_rate'] * 100:.1f}% ({s.get('fallback_comp_cap_unmet_count', 0):,}/{s['total_decision_points']:,}) / {s['edic_no_safe_halt_count']} / {s.get('true_residual_worsening_or_edic_breach_count', s['residual_guard_breach_count'])}",  # noqa: E501
            im_s,
        ])
    _write_csv_md("table2_adaptive_outcomes", hdr, rows)


def _build_supp_tables(led: dict[str, Any]) -> None:
    # S1: Complete untruncated 16-row OAR registry + provisional CV flags
    reg = pd.read_csv(REPO_ROOT / "manifests" / "clinical_ntcp_registry.csv")
    hdr_s1 = ["Site", "Organ", "Model", "TD50/b0", "m/b1", "n/b2", "α/β", "τ", "Uncertainty source", "Full primary citation"]  # noqa: E501
    rows_s1 = []
    for _, r in reg.iterrows():
        p0 = f"{float(r['TD50_Gy']):.1f}" if pd.notna(r["TD50_Gy"]) else f"{float(r['logistic_intercept']):.2f}"  # noqa: E501
        p1 = f"{float(r['m_val']):.2f}" if pd.notna(r["m_val"]) else f"{float(r['logistic_beta1']):.4f}"  # noqa: E501
        p2 = f"{float(r['n_val']):.2f}" if pd.notna(r["n_val"]) else f"{float(r['logistic_beta2']):.4f}"  # noqa: E501
        ab = f"{float(r['alpha_beta_Gy']):.1f}" if pd.notna(r["alpha_beta_Gy"]) else "—"
        usrc = str(r.get("outer_param_source", "PROVISIONAL_CV_ASSUMPTION"))
        rows_s1.append([
            str(r["site_id"]), _ORG_LBL.get(str(r["organ_id"]), str(r["organ_id"])),
            str(r["model_family"]), p0, p1, p2, ab, f"{float(r['hard_feasibility_threshold_tau']) * 100:.0f}%",  # noqa: E501
            usrc, str(r["source_citation"]),
        ])
    _write_csv_md("supp_table_s1_oar_and_kinetics", hdr_s1, rows_s1)

    # S2: 3-axis calibration + all-10 Sobol + LQL + dose rate + top-64 truncation error
    p4a = led["phase4a_calibration_summary"]
    p5 = led["phase5_sensitivity_summary"]
    hdr_s2 = ["Section / Site", "Metric / Weights", "Value / 95% CI", "Detail / Truncation audit"]
    rows_s2: list[list[str]] = []
    for key, lbl in (
        ("protocol_a_chronological", "Protocol A Chrono (n=2,568)"),
        ("protocol_c_experiment_clustered", "Protocol C Paper-Cluster (510 canonical / 513 DOIs)"),
        ("cell_line_5fold", "Cell-Line 5-Fold (341 groups)"),
    ):
        sw, ci = p4a["stacking_weights"][key], p4a["stacking_ci95"][key]
        rows_s2.append([
            lbl,
            f"LQ {sw['LQ']:.3f}, LQL {sw['LQL']:.3f}, USC {sw['USC']:.3f}, IndRep {sw['IndRep']:.3f}",  # noqa: E501
            f"Dominant CI: {max(ci.values(), key=lambda c: c[1])}", "HMC R̂ ≤ 1.0051, 0 div.",
        ])
    for cid in _SITE_ORDER:
        ld = p5["lql_dose_rate_edic_audit"][cid]
        dr = ld["dose_rate_sensitivity"]
        tr = led["phase4b_mpc_summary"]["sites"][cid]["lookahead_top64_vs_2000_audit"]
        sd = p5["global_sensitivity_joint_8plus2"].get(cid)
        s_txt = ", ".join(f"{_PARAM_LBL.get(x['param'], x['param'])}={x['S_Ti']:.3f}" for x in sd["all_parameters"]) if sd else "—"  # noqa: E501
        if tr.get("status") != "EVALUATED" or tr.get("action_agreement_rate") is None:
            tr_txt = "Not evaluated (no multi-action feasible set; n=0)"
        else:
            st_lbl = "PASS" if tr.get("regret_gate_passed") else "FAIL"
            tr_txt = (
                f"n={int(tr['n_decisions_audited'])} ({int(tr['n_chunks_audited'])} chunks, "
                f"{int(tr['n_unique_anatomies_covered'])} anatomies), "
                f"agree={tr['action_agreement_rate'] * 100:.2f}%, "
                f"regret mean={tr['mean_chosen_etcp_regret']:.2e} / "
                f"max={tr['max_chosen_etcp_regret']:.4f} ({st_lbl})"
            )
        rows_s2.append([
            _CLIN_LBL[cid],
            f"LQL |ΔNTCP|={ld['max_abs_delta_ntcp_lql_vs_lq'] * 100:.2f}%; DR 60→1440: {dr['60_gy_h']['tcp_eot']:.4f}→{dr['1440_gy_h']['tcp_eot']:.4f}",  # noqa: E501
            tr_txt,
            f"Sobol S_Ti: {s_txt}",
        ])
    for cid in _SITE_ORDER:
        s4b = led["phase4b_mpc_summary"]["sites"][cid]
        ai = s4b["anatomy_clustered_inference"]
        sa = s4b.get("adverse_oar_susceptibility_stress_audit") or {}
        b25, b10 = sa.get("bottom_25pct_most_susceptible", {}), sa.get("bottom_10pct_most_susceptible", {})  # noqa: E501
        rows_s2.append([
            f"Sign/Perm/Skew — {_CLIN_LBL[cid]}",
            f"ΔP+ Sign {_fmt_p(ai.get('delta_p_plus_sign_test_p'))} ({ai.get('delta_p_plus_sign_n_pos')}/{ai.get('delta_p_plus_sign_n_nonzero')}), Perm {_fmt_p(ai.get('delta_p_plus_permutation_p'))}",  # noqa: E501
            f"NI Sign {_fmt_p(ai.get('delta_comp_ni_sign_test_p'))} ({ai.get('delta_comp_ni_sign_n_below')}/{ai.get('delta_comp_ni_sign_n_nonzero')}), Perm {_fmt_p(ai.get('delta_comp_ni_permutation_p'))}",  # noqa: E501
            f"skew(ΔP+)={ai.get('delta_p_plus_skewness')}, z={ai.get('delta_p_plus_n_zeros')}; skew(Δcomp)={ai.get('delta_comp_skewness')}, z={ai.get('delta_comp_n_zeros')}",  # noqa: E501
        ])
        if sa:
            rows_s2.append([
                f"OAR-RE Stress — {_CLIN_LBL[cid]}",
                f"b25% tox {b25.get('hat_p_comp_std', 0)*100:.2f}→{b25.get('hat_p_comp_mpc', 0)*100:.2f}%, medΔP+={b25.get('median_delta_p_plus', 0):+.3f}",  # noqa: E501
                f"b10% tox {b10.get('hat_p_comp_std', 0)*100:.2f}→{b10.get('hat_p_comp_mpc', 0)*100:.2f}%, medΔP+={b10.get('median_delta_p_plus', 0):+.3f}",  # noqa: E501
                f"cleared={sa.get('nominal_guard_accept_count')}, RE>10%/Δ>2%={sa.get('nominal_guard_accept_re_exceed_rate', 0)*100:.2f}% (Δ>2%={sa.get('realized_comp_ntcp_delta_gt_2pct_given_cleared_rate', 0)*100:.2f}%, bin|cl={sa.get('realized_binary_tox_rate_given_cleared')})",  # noqa: E501
            ])
        fb_u = s4b.get("fallback_comp_cap_unmet_count", 0)
        fb_nw = s4b.get("fallback_nonworsening_vs_baseline_count", 0)
        fb_tr = s4b.get("true_residual_worsening_or_edic_breach_count", s4b.get("residual_guard_breach_count", 0))  # noqa: E501
        rows_s2.append([
            f"F-01 Fallback — {_CLIN_LBL[cid]}",
            f"cap-unmet (>8.5%): {fb_u:,}/{s4b['total_decision_points']:,} ({s4b.get('fallback_comp_cap_unmet_rate', 0)*100:.2f}%)",  # noqa: E501
            f"baseline non-worsening: {fb_nw:,}; EDIC-pass: {s4b.get('fallback_edic_pass_count', 0):,}",  # noqa: E501
            f"true worsening/EDIC breach={fb_tr}; EDIC halts={s4b['edic_no_safe_halt_count']}",
        ])
    _write_csv_md("supp_table_s2_calibration_sensitivity", hdr_s2, rows_s2)

    # S3 & S4: Complete exhaustive taxonomy + winning day-by-day calendars
    tax = pd.read_csv(_RES / "l2_exhaustive_weekday_taxonomy.csv")
    _write_csv_md("supp_table_s3_taxonomy", list(tax.columns), [[_CLIN_LBL.get(str(v), str(v)) for v in r] for r in tax.values.tolist()])  # noqa: E501
    cal = pd.read_csv(_RES / "l2_winning_schedules_calendars.csv")
    _write_csv_md("supp_table_s4_calendars", list(cal.columns), [[_CLIN_LBL.get(str(v), str(v)) for v in r] for r in cal.values.tolist()])  # noqa: E501

    # S5: Mutually exclusive cohort attrition, 263-DICOM/211-ROI audit, & OpenKBP n=167
    dcm = json.loads((_AUD / "l2_dicom_geometry_validation_audit.json").read_text(encoding="utf-8"))
    ok = p5["openkbp_n167_sensitivity"]
    rows_s5 = [
        ["Attrition — NSCLC (PortPy.AI)", "201 screened → 96 aligned", "102 miss OAR; 3 align. fail", "96 RT-alone feasible; 91 concurrent-CRT feasible subset (+5 CRT-infeasible)"],  # noqa: E501
        ["Attrition — Prostate (PortPy.AI)", "129 screened → 115 aligned", "14 miss required OAR", "115/115 baseline-feasible; patient-planning CT with external body contour"],  # noqa: E501
        ["Attrition — OpenKBP HNSCC (total)", "340 total → 200 w/ doses", "40 val. + 100 test unlabelled", "De-identified TCIA CT/contours paired with challenge-generated planning doses"],  # noqa: E501
        ["Attrition — OpenKBP 4-OAR primary", "200 train → 78 complete → 31 feas.", "122 excl.; 47 base-infeas.", "122 excl.: 89 larynx only; 8 cord; 7 brainstem+larynx; 5 brainstem; 3 R.parotid; 3 brainstem+cord; 2 BS+Lx+LP+RP; 1 Lx+LP; 1 LP; 1 BS+LP+RP+SC; 1 Lx+LP+RP; 1 LP+RP"],  # noqa: E501
        ["Attrition — OpenKBP 3-OAR sens.", "200 train → 167 (all 78 + 89 Lx-only)", "33 miss ≥1 core OAR", "128 base-feas. (incl. all 31 primary), 39 infeas.; 33 excl.: 12 BS, 8 SC, 3 RP, 3 BS+SC, 2 LP, 2 LP+RP, 2 BS+LP+RP, 1 BS+LP+RP+SC; never pooled"],  # noqa: E501
        ["DICOM & Bbox Audit (Tier 1)", f"{dcm['valid_count']}/{dcm['total_dicoms_audited']} valid", f"failures={dcm['failure_count']}; miss CT={dcm['ct_meta_missing_count']}", f"bbox min={dcm['min_dose_inside_ct_bbox_frac']}, med={dcm['median_dose_inside_ct_bbox_frac']}; GFOV={dcm['gfov_modes']}; rev={dcm['reversed_slice_count']}; non_axial={dcm['non_identity_iop_count']}"],  # noqa: E501
        ["ROI Containment Audit (Tier 2)", f"{dcm['ingested_complete_oar_roi_ge_99pct_count']}/211 plans", "≤1.0% out-of-grid voxels", "96 NSCLC + 115 prostate ingested complete-OAR plans; missing CT FrameOfReferenceUID noted as provenance limit"],  # noqa: E501
    ]
    for rn, rv in ok.get("roles", {}).items():
        rows_s5.append([
            f"OpenKBP n=167 ({rn})", f"TCP={rv['tcp_eot']:.4f}", f"mean 3-OAR P+={rv['mean_p_plus_3oar']:.4f}",  # noqa: E501
            f"feas={rv['pct_patients_3oar_feasible']:.2f}%; worst={rv['worst_ntcp_by_oar']}",
        ])
    _write_csv_md("supp_table_s5_dicom_and_n167", ["Audit / Cohort / Sensitivity", "Primary stat", "Secondary stat", "Details"], rows_s5)  # noqa: E501


def main() -> int:
    if _OUT.exists():
        for old in _OUT.glob("*"):
            old.unlink()
    led = json.loads((_RES / "l2_manuscript_ledger.json").read_text(encoding="utf-8"))
    _build_main_table1(led)
    _build_main_table2(led)
    _build_supp_tables(led)
    print(f"Built 2 main + 5 supp tables -> {_OUT.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
