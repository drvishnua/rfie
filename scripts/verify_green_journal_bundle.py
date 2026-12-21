"""Automated Manuscript Consistency Check for the Green Journal bundle (SCI-31 / R9).

NOTE: This is an automated programmatic consistency and blinding check ONLY;
it is NOT a substitute for independent scientific peer review.
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from typing import Any

from docx import Document

from rfie.config import MANIFEST_DIR, REPO_ROOT

_REQUIRED_PHRASES: tuple[str, ...] = (
    "hypothesis-generating",
    "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR",
    "PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION",
    "6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16",
    "model_conditional_cross_cohort_extrapolation",
    "UNATTAINABLE_BASELINE_GT_5PCT",
    "SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION",
    "EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY",
    "OSF_Deviation_002",
    "LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL",
)

_FORBIDDEN_PHRASES: tuple[str, ...] = (
    "causal adaptive",
    "167 unseen",
    "unseen hnscc",
    "external validation on 167",
    "7 rs",
    "seven rs",
    "gortec 2007-01",
    "reduced or maintained across all six",
    "341-cell-line holdout",
    "raise hnscc control",
)

_AUTHOR_STRINGS: tuple[str, ...] = (
    "vishnu", "alagarsamy", "yuvalakshmi", "ilango", "drvishnua",
    "0009-0006-1420-9042", "zenodo", "25137473", "osf.io",
)
_PLACEHOLDER_TOKENS: tuple[str, ...] = ("[ADD", "[CITE", "[ANONYMIZED")
_LATEX_RE = re.compile(r"\\[A-Za-z]+|\$|_\{|\^\{")

_CLINICAL_FIGS: tuple[str, ...] = (
    "fig1_study_design_and_radiobiology",
    "fig2_winning_vs_losing_taxonomy",
    "fig3_top_schedules_calendar_gallery",
    "fig4_kinetics_and_oar_eqd2",
    "fig5_open_loop_vs_adaptive_outcomes",
    "fig6_cell_cycle_immune_and_guardrails",
)


def _extract_section(txt: str, start_hdr: str, end_hdr: str) -> str:
    i0 = txt.index(start_hdr) + len(start_hdr)
    i1 = txt.index(end_hdr, i0)
    return txt[i0:i1]


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _check_table_csv_parity(rsum: dict[str, Any]) -> bool:
    t_dir = REPO_ROOT / "manuscript" / "tables"
    assert (t_dir / "tables_manifest.json").is_file(), "Missing tables_manifest.json"
    with (t_dir / "table3_phase4a_calibration_and_h1_verdicts.csv").open(encoding="utf-8") as fh:
        t3 = {r["Config-Stratum"]: r for r in csv.DictReader(fh)}
    ver = rsum["phase4a_calibration_and_h1"]["set_b_h1_verdicts"]
    for cid in ("1A_HNSCC_Pure", "3_PROSTATE"):
        assert t3[cid]["E[dP+] (best_h1a)"] != t3[cid]["E[dP+] (h1b_champ)"]
        exp_b = f"{float(ver[cid]['e_setB_delta_p_plus_best_h1a']):+.4f}"
        assert t3[cid]["E[dP+] (best_h1a)"] == exp_b
    with (t_dir / "table4_phase4b_h4_adaptive_mpc_results.csv").open(encoding="utf-8") as fh:
        t4 = {r["Cohort"]: r for r in csv.DictReader(fh)}
    sites = rsum["phase4b_h4_adaptive_mpc"]["sites"]
    exp_1a = f"{float(sites['1A_HNSCC_Pure']['median_delta_p_plus_vs_std']):+.4f}"
    exp_3 = f"{float(sites['3_PROSTATE']['median_delta_p_plus_vs_std']):+.4f}"
    assert t4["1A_HNSCC_Pure"]["Med dP+ vs S_std"] == exp_1a
    assert t4["3_PROSTATE"]["Med dP+ vs S_std"] == exp_3
    return True


_CHECK_ACRONYMS: tuple[str, ...] = (
    "HNSCC", "NSCLC", "LKB", "DVH", "EQD2", "OAR", "TCP", "NTCP", "BID", "EDIC", "CRT", "GBM", "HMC",  # noqa: E501
)


def _check_abstract_acronyms(abs_txt: str) -> list[str]:
    """Fail if any listed acronym appears in the Abstract before being expanded as (ACR)."""
    bad: list[str] = []
    for acr in _CHECK_ACRONYMS:
        m = re.search(rf"\b{re.escape(acr)}\b", abs_txt)
        if m is None:
            continue
        exp = re.search(rf"\({re.escape(acr)}\)", abs_txt)
        if exp is None or exp.start() > m.start():
            bad.append(acr)
    return bad


def _verify_docx_tables_and_counts(doc: Any, rsum: dict[str, Any]) -> tuple[int, int, int, list[str]]:  # noqa: E501
    assert len(doc.tables) >= 3, f"Expected >= 3 tables in DOCX, got {len(doc.tables)}"
    t1_txt = "\n".join(c.text for r in doc.tables[0].rows for c in r.cells)
    with (MANIFEST_DIR / "clinical_ntcp_registry.csv").open(encoding="utf-8") as fh:
        reg_taus = {f"{round(float(r['hard_feasibility_threshold_tau']) * 100)}%" for r in csv.DictReader(fh)}  # noqa: E501
    for pct in reg_taus:
        assert pct in t1_txt, f"Missing registry tau {pct} in DOCX Table 1"
    assert "1.8 Gy" in t1_txt and "Pericardium" in t1_txt, "Missing Prostate 1.8 Gy or Pericardium in DOCX Table 1"  # noqa: E501

    t3_txt = "\n".join(c.text for r in doc.tables[2].rows for c in r.cells)
    sites = rsum["phase4b_h4_adaptive_mpc"]["sites"]
    for cid, s in sites.items():
        v_str = f"{int(s['v_patients']):,}"
        assert v_str in t3_txt, f"Missing V={v_str} ({cid}) in DOCX Table 3"
    assert "5,357" in t3_txt, "Missing 1B required 5,357 disclosure in DOCX Table 3"

    all_p = [p.text for p in doc.paragraphs]
    i_bg = next(i for i, t in enumerate(all_p) if "Background and Purpose:" in t)
    i_kw = next(i for i, t in enumerate(all_p) if t.startswith("Keywords:"))
    abs_txt = "\n".join(all_p[i_bg:i_kw])
    abs_ws = _word_count(abs_txt)
    abs_rx = len(re.findall(r"\b\w+\b", abs_txt))
    assert abs_ws <= 235, f"DOCX Abstract whitespace words {abs_ws} > 235"
    assert abs_rx <= 248, f"DOCX Abstract regex tokens {abs_rx} > 248"
    unexp = _check_abstract_acronyms(abs_txt)
    assert not unexp, f"Unexpanded acronyms in DOCX Abstract: {unexp}"

    i_in = next(i for i, t in enumerate(all_p) if t.startswith("1. Introduction"))
    i_fl = next(i for i, t in enumerate(all_p) if t.startswith("Figure Legends"))
    body_ws = _word_count("\n".join(all_p[i_in:i_fl]))
    return abs_ws, abs_rx, body_ws, unexp


def verify_green_journal_bundle() -> dict[str, Any]:
    """Run Green Journal compliance, blinding, word-count, zero-LaTeX, and numeric audits."""
    gj_dir = REPO_ROOT / "manuscript" / "green_journal"
    main_p = gj_dir / "manuscript_main_green_journal.md"
    supp_p = gj_dir / "supplementary_material_green_journal.md"
    hi_p = gj_dir / "highlights.md"
    tp_p = gj_dir / "title_page.md"
    cl_p = gj_dir / "cover_letter_green_journal.md"
    for p in (main_p, supp_p, hi_p, tp_p, cl_p):
        assert p.is_file(), f"Missing Green Journal file: {p}"

    main_txt = main_p.read_text(encoding="utf-8")
    supp_txt = supp_p.read_text(encoding="utf-8")
    hi_lines = [
        ln.lstrip("- ").strip()
        for ln in hi_p.read_text(encoding="utf-8").splitlines()
        if ln.strip().startswith("-")
    ]
    assert len(hi_lines) == 5, f"Expected 5 highlight bullets, got {len(hi_lines)}"
    hi_lengths = [len(b) for b in hi_lines]
    bad_hi = [(i + 1, len(b), b) for i, b in enumerate(hi_lines) if len(b) > 85]
    assert not bad_hi, f"Highlights > 85 chars: {bad_hi}"

    for md_p in sorted(gj_dir.glob("*.md")):
        md_txt = md_p.read_text(encoding="utf-8")
        found_ph = [t for t in _PLACEHOLDER_TOKENS if t in md_txt]
        assert not found_ph, f"Unresolved placeholders in {md_p.name}: {found_ph}"

    for name, content in (("main", main_txt), ("supplementary", supp_txt)):
        found = [s for s in _AUTHOR_STRINGS if s in content.lower()]
        assert not found, f"Blinding/OSF leak in {name}: {found}"

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    combined_low = (
        main_txt + "\n" + supp_txt + "\n" + hi_p.read_text(encoding="utf-8")
        + "\n" + cl_p.read_text(encoding="utf-8") + "\n" + readme_txt
    ).lower()
    bad_claims = [c for c in _FORBIDDEN_PHRASES if c in combined_low]
    assert not re.search(r"(nsclc|2a)[^.\n]{0,120}non-significant|non-significant[^.\n]{0,120}(nsclc|2a)", combined_low)  # noqa: E501
    assert not re.search(r"openkbp[^.\n]{0,80}cc-by-4\.0|cc-by-4\.0[^.\n]{0,80}openkbp", combined_low)  # noqa: E501
    assert not bad_claims, f"Forbidden phrases found: {bad_claims}"

    combined = main_txt + "\n" + supp_txt + "\n" + readme_txt
    missing_phrases = [p for p in _REQUIRED_PHRASES if p not in combined]
    assert not missing_phrases, f"Missing mandatory v3.4.9a phrases: {missing_phrases}"

    fig_dir = gj_dir / "figures"
    for stem in _CLINICAL_FIGS:
        for ext in (".png", ".svg"):
            fp = fig_dir / f"{stem}{ext}"
            assert fp.is_file() and fp.stat().st_size > 10_000, f"Missing/empty figure: {fp}"

    rsum = json.loads((REPO_ROOT / "results" / "phase5" / "results_summary.json").read_text(encoding="utf-8"))  # noqa: E501
    p4a = rsum["phase4a_calibration_and_h1"]
    p4b = rsum["phase4b_h4_adaptive_mpc"]
    checks: list[tuple[str, str]] = [
        ("direct_sf", f"{p4a['direct_sf_count']:,}"),
        ("setA_rhat", f"{p4a['rank_split_rhat_max']:.4f}"),
        ("setA_ess", f"{p4a['bulk_ess_min']:,.1f}"),
        ("h1a_1a", f"{p4a['set_b_h1_verdicts']['1A_HNSCC_Pure']['p_setB_h1a_union']*100:.2f}%"),
        ("p4b_1a_dp", f"+{p4b['sites']['1A_HNSCC_Pure']['median_delta_p_plus_vs_std']:.4f}"),
        ("p4b_3_dp", f"+{p4b['sites']['3_PROSTATE']['median_delta_p_plus_vs_std']:.4f}"),
        ("p4b_2a_tox", f"{p4b['sites']['2A_NSCLC_Belderbos_RT']['hat_p_comp_mpc']*100:.2f}%"),
    ]
    main_norm = main_txt.replace("{,}", ",").replace("\\%", "%")
    missing_nums = [(k, v) for k, v in checks if v not in main_norm]
    assert not missing_nums, f"Numeric parity mismatches vs results_summary.json: {missing_nums}"
    table_csv_parity = _check_table_csv_parity(rsum)

    docx_dir = gj_dir / "docx"
    expected_docx = (
        "01_Cover_Letter.docx", "02_Title_Page.docx", "03_Highlights.docx",
        "04_Manuscript_Blinded.docx", "05_Supplementary_Material_Blinded.docx",
    )
    bold_hits = 0
    latex_hits = 0
    abs_ws, abs_rx, body_ws = 0, 0, 0
    abs_unexp: list[str] = []
    for fn in expected_docx:
        bp = docx_dir / fn
        assert bp.is_file(), f"Missing DOCX: {fn}"
        doc = Document(str(bp))
        cp = doc.core_properties
        assert cp.created is not None and cp.created.year == 2026, f"Stale created date in {fn}"
        assert cp.modified is not None and cp.modified.year == 2026, f"Stale modified date in {fn}"
        chunks = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                chunks.extend(c.text for c in row.cells)
        for sec in doc.sections:
            chunks.extend(p.text for p in sec.header.paragraphs)
            chunks.extend(p.text for p in sec.footer.paragraphs)
        full_txt = "\n".join(chunks)
        matches = _LATEX_RE.findall(full_txt)
        latex_hits += len(matches)
        assert not matches, f"Literal LaTeX in {fn}: {matches[:5]}"
        b_cnt = full_txt.count("**")
        bold_hits += b_cnt
        assert b_cnt == 0, f"Literal markdown bold '**' in {fn}: {b_cnt}"
        with zipfile.ZipFile(bp) as zf:
            core_xml = zf.read("docProps/core.xml").decode("utf-8", errors="ignore")
            assert "2013-12-23" not in core_xml, f"Stale 2013-12-23 timestamp in {fn}"
            if "Blinded" in fn:
                assert not (cp.author or cp.last_modified_by or cp.comments), f"Metadata leak in {fn}"  # noqa: E501
                found_doc = [s for s in _AUTHOR_STRINGS if s in full_txt.lower()]
                assert not found_doc, f"Blinding leak in {fn}: {found_doc}"
                xml_txt = zf.read("word/document.xml").decode("utf-8", errors="ignore").lower()
                found_xml = [s for s in _AUTHOR_STRINGS if s in xml_txt]
                assert not found_xml, f"XML blinding leak in {fn}: {found_xml}"
                if fn == "04_Manuscript_Blinded.docx":
                    assert "w:lnnumtype" in xml_txt, "Missing continuous line numbering in 04"
                    abs_ws, abs_rx, body_ws, abs_unexp = _verify_docx_tables_and_counts(doc, rsum)

    tp_txt = tp_p.read_text(encoding="utf-8")
    yuva_ok = "0009-0003-1576-1988" in tp_txt and "0009-0003-1576-1988" in cl_p.read_text(encoding="utf-8")  # noqa: E501
    assert yuva_ok, "Missing Dr. Yuvalakshmi Ilango ORCID in title_page or cover_letter"
    return {
        "docx_abstract_whitespace_words": abs_ws,
        "docx_abstract_regex_tokens": abs_rx,
        "abstract_unexpanded_acronyms": abs_unexp,
        "docx_body_words": body_ws,
        "highlight_char_lengths": hi_lengths,
        "numeric_checks_passed": len(checks),
        "table_csv_parity": table_csv_parity,
        "docx_table1_registry_parity": True,
        "docx_table3_cohort_parity": True,
        "docx_metadata_dates_clean": True,
        "docx_verified": len(expected_docx),
        "docx_literal_latex_hits": latex_hits,
        "docx_literal_markdown_bold_hits": bold_hits,
        "yuvalakshmi_orcid_present": yuva_ok,
        "forbidden_phrase_hits": len(bad_claims),
        "blinding_clean": True,
    }


def main() -> int:
    print(json.dumps(verify_green_journal_bundle(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
