"""Automated Manuscript Consistency Check for the Green Journal bundle (SCI-31).

NOTE: This is an automated programmatic consistency and blinding check ONLY;
it is NOT a substitute for independent scientific peer review.
"""

from __future__ import annotations

import json
import re
import zipfile
from typing import Any

from docx import Document

from rfie.config import REPO_ROOT

_REQUIRED_PHRASES: tuple[str, ...] = (
    "hypothesis-generating",
    "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR",
    "PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION",
    "6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16",
    "Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4",  # noqa: E501
    "model_conditional_cross_cohort_extrapolation",
    "UNATTAINABLE_BASELINE_GT_5PCT",
    "SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION",
    "EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY",
    "OSF_Deviation_002",
    "LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL",
)

_FORBIDDEN_OVERCLAIMS: tuple[str, ...] = (
    "causal adaptive control",
    "causal adaptive mpc",
    "all four primary safety sites passed",
)

_AUTHOR_STRINGS: tuple[str, ...] = (
    "vishnu", "alagarsamy", "yuvalakshmi", "ilango", "drvishnua",
    "0009-0006-1420-9042", "zenodo", "25137473",
)
_PLACEHOLDER_TOKENS: tuple[str, ...] = ("[ADD", "[CITE", "[ANONYMIZED")

_CLINICAL_FIGS: tuple[str, ...] = (
    "fig1_revisiting_fractionation_7r_concept",
    "fig2_top_schedules_calendar_gallery",
    "fig3_surviving_fraction_and_oar_eqd2",
    "fig4_open_loop_vs_adaptive_clinical_outcomes",
    "fig5_7r_sensitivity_and_guardrails",
)


def _extract_section(txt: str, start_hdr: str, end_hdr: str) -> str:
    i0 = txt.index(start_hdr) + len(start_hdr)
    i1 = txt.index(end_hdr, i0)
    return txt[i0:i1]


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _check_sequential_citations(
    body_txt: str, pattern: str, expected: list[str], label: str
) -> None:
    seen: list[str] = []
    for m in re.finditer(pattern, body_txt):
        tok = m.group(1)
        if tok not in seen:
            seen.append(tok)
    assert seen == expected, f"{label} sequential order mismatch: got {seen}, expected {expected}"


def verify_green_journal_bundle() -> dict[str, Any]:
    """Run Green Journal compliance, blinding, word-count, overclaim, and numeric audits."""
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
        low = content.lower()
        found = [s for s in _AUTHOR_STRINGS if s in low]
        assert not found, f"Author-identifying strings found in {name}: {found}"

    combined_low = (main_txt + "\n" + supp_txt + "\n" + cl_p.read_text(encoding="utf-8")).lower()
    bad_claims = [c for c in _FORBIDDEN_OVERCLAIMS if c in combined_low]
    assert not bad_claims, f"Forbidden causal/overclaim strings found: {bad_claims}"

    abs_txt = _extract_section(main_txt, "## Abstract", "**Keywords:**")
    abs_words = _word_count(abs_txt)
    assert abs_words <= 250, f"Abstract exceeds 250 words: {abs_words}"

    body_txt = _extract_section(main_txt, "## 1. Introduction", "## Acknowledgements and Declarations")  # noqa: E501
    body_words = _word_count(body_txt)
    assert 2500 <= body_words <= 3500, f"Main body word count {body_words} outside [2500, 3500]"

    _check_sequential_citations(body_txt, r"\*\*Figure (\d+)[A-Za-z0-9\u2013-]*\*\*", ["1", "2", "3", "4", "5"], "Figures")  # noqa: E501
    _check_sequential_citations(body_txt, r"\*\*Table (\d+)\*\*", ["1", "2", "3"], "Main Tables")
    _check_sequential_citations(body_txt, r"\*\*Supplementary Table (S\d+)\*\*", ["S1", "S2", "S3", "S4", "S5", "S6"], "Supp Tables")  # noqa: E501

    combined = main_txt + "\n" + supp_txt
    missing_phrases = [p for p in _REQUIRED_PHRASES if p not in combined]
    assert not missing_phrases, f"Missing mandatory v3.4.9a phrases: {missing_phrases}"

    # Verify all 5 clinical figures (300 dpi PNG + SVG)
    fig_dir = gj_dir / "figures"
    for stem in _CLINICAL_FIGS:
        for ext in (".png", ".svg"):
            fp = fig_dir / f"{stem}{ext}"
            assert fp.is_file() and fp.stat().st_size > 10_000, f"Missing/empty figure: {fp}"

    # Exact numeric parity against results/phase5/results_summary.json (39b98ec)
    rsum = json.loads((REPO_ROOT / "results" / "phase5" / "results_summary.json").read_text(encoding="utf-8"))  # noqa: E501
    p4a = rsum["phase4a_calibration_and_h1"]
    p4b = rsum["phase4b_h4_adaptive_mpc"]
    p5 = rsum["phase5_sensitivity_and_viz"]
    checks: list[tuple[str, str]] = [
        ("direct_sf", f"{p4a['direct_sf_count']:,}"),
        ("setA_rhat", f"{p4a['rank_split_rhat_max']:.4f}"),
        ("setA_ess", f"{p4a['bulk_ess_min']:.1f}"),
        ("h1a_1a", f"{p4a['set_b_h1_verdicts']['1A_HNSCC_Pure']['p_setB_h1a_union']:.6f}"),
        ("h1a_3", f"{p4a['set_b_h1_verdicts']['3_PROSTATE']['p_setB_h1a_union']*100:.1f}%"),
        ("p4b_1a_dp", f"+{p4b['sites']['1A_HNSCC_Pure']['median_delta_p_plus_vs_std']:.3f}"),
        ("p4b_3_dp", f"+{p4b['sites']['3_PROSTATE']['median_delta_p_plus_vs_std']:.3f}"),
        ("p4b_2a_tox", f"{p4b['sites']['2A_NSCLC_Belderbos_RT']['hat_p_comp_mpc']*100:.2f}%"),
        ("w95_huang", f"{p5['ntcp_and_lql_audits']['w95_5_therapeutic_window']['2B_NSCLC_Huang_CRT']['S_std']['zero_dose_ntcp']*100:.2f}%"),  # noqa: E501
    ]
    missing_nums = [(k, v) for k, v in checks if v not in combined]
    assert not missing_nums, f"Numeric parity mismatches vs results_summary.json: {missing_nums}"

    # DOCX verification
    docx_dir = gj_dir / "docx"
    expected_docx = (
        "01_Cover_Letter.docx", "02_Title_Page.docx", "03_Highlights.docx",
        "04_Manuscript_Blinded.docx", "05_Supplementary_Material_Blinded.docx",
    )
    for fn in expected_docx:
        assert (docx_dir / fn).is_file(), f"Missing DOCX: {fn}"

    for bname in ("04_Manuscript_Blinded.docx", "05_Supplementary_Material_Blinded.docx"):
        bp = docx_dir / bname
        doc = Document(str(bp))
        cp = doc.core_properties
        assert not (cp.author or cp.last_modified_by or cp.comments), f"Metadata leak in {bname}"
        text_chunks = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                text_chunks.extend(c.text for c in row.cells)
        for sec in doc.sections:
            text_chunks.extend(p.text for p in sec.header.paragraphs)
            text_chunks.extend(p.text for p in sec.footer.paragraphs)
        low_doc = "\n".join(text_chunks).lower()
        found_doc = [s for s in _AUTHOR_STRINGS if s in low_doc]
        assert not found_doc, f"Blinding leak in {bname}: {found_doc}"
        with zipfile.ZipFile(bp) as zf:
            xml_txt = zf.read("word/document.xml").decode("utf-8", errors="ignore").lower()
            found_xml = [s for s in _AUTHOR_STRINGS if s in xml_txt]
            assert not found_xml, f"XML blinding leak in {bname}: {found_xml}"
            if bname == "04_Manuscript_Blinded.docx":
                assert "w:lnnumtype" in xml_txt, "Missing continuous line numbering in 04_Manuscript"  # noqa: E501

    return {
        "abstract_words": abs_words,
        "body_words": body_words,
        "highlight_char_lengths": hi_lengths,
        "numeric_checks_passed": len(checks),
        "docx_verified": len(expected_docx),
        "blinding_clean": True,
        "causal_overclaims": 0,
    }


def main() -> int:
    res = verify_green_journal_bundle()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
