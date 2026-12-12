"""Programmatic verifier for the Radiotherapy and Oncology (Green Journal) bundle."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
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
)

_AUTHOR_STRINGS: tuple[str, ...] = (
    "vishnu",
    "alagarsamy",
    "yuvalakshmi",
    "ilango",
    "drvishnua",
    "0009-0006-1420-9042",
    "zenodo",
    "25137473",
)
_PLACEHOLDER_TOKENS: tuple[str, ...] = ("[ADD", "[CITE", "[ANONYMIZED")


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
    """Run all Green Journal compliance, blinding, word-count, and numeric audits."""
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
    assert 4 <= len(hi_lines) <= 5, f"Expected 4-5 highlight bullets, got {len(hi_lines)}"
    hi_lengths = [len(b) for b in hi_lines]
    bad_hi = [(i + 1, len(b), b) for i, b in enumerate(hi_lines) if len(b) > 85]
    assert not bad_hi, f"Highlights > 85 chars: {bad_hi}"

    # Placeholder & blinding checks across Markdown files
    for md_p in sorted(gj_dir.glob("*.md")):
        md_txt = md_p.read_text(encoding="utf-8")
        found_ph = [t for t in _PLACEHOLDER_TOKENS if t in md_txt]
        assert not found_ph, f"Unresolved placeholders in {md_p.name}: {found_ph}"

    for name, content in (("main", main_txt), ("supplementary", supp_txt)):
        low = content.lower()
        found = [s for s in _AUTHOR_STRINGS if s in low]
        assert not found, f"Author-identifying strings found in {name}: {found}"

    # Word count checks
    abs_txt = _extract_section(main_txt, "## Abstract", "**Keywords:**")
    abs_words = _word_count(abs_txt)
    assert abs_words <= 250, f"Abstract exceeds 250 words: {abs_words}"

    body_txt = _extract_section(main_txt, "## 1. Introduction", "## Acknowledgements and Declarations")  # noqa: E501
    body_words = _word_count(body_txt)
    assert 2500 <= body_words <= 3500, f"Main body word count {body_words} outside [2500, 3500]"

    # Sequential Figure (1-5) and Table (1-3, S1-S5) checks in body
    _check_sequential_citations(body_txt, r"\*\*Figure (\d+)[A-Za-z0-9\u2013-]*\*\*", ["1", "2", "3", "4", "5"], "Figures")  # noqa: E501
    _check_sequential_citations(body_txt, r"\*\*Table (\d+)\*\*", ["1", "2", "3"], "Main Tables")
    _check_sequential_citations(body_txt, r"\*\*Supplementary Table (S\d+)\*\*", ["S1", "S2", "S3", "S4", "S5"], "Supp Tables")  # noqa: E501

    # Mandatory phrases & 16 headline numeric claims across main + supp
    combined = main_txt + "\n" + supp_txt
    missing_phrases = [p for p in _REQUIRED_PHRASES if p not in combined]
    assert not missing_phrases, f"Missing mandatory v3.4.9a phrases: {missing_phrases}"

    rsum = json.loads((REPO_ROOT / "results" / "phase5" / "results_summary.json").read_text(encoding="utf-8"))  # noqa: E501
    p4a = rsum["phase4a_calibration_and_h1"]
    p4b = rsum["phase4b_h4_adaptive_mpc"]
    p5 = rsum["phase5_sensitivity_and_viz"]
    checks: list[tuple[str, str]] = [
        ("in_vitro_records", f"{p4a['mcmc_diagnostics']['set_a']['ess_min']:,.1f}"),
        ("set_a_rhat", str(p4a["mcmc_diagnostics"]["set_a"]["split_rhat_max"])),
        ("set_b_rhat", str(p4a["mcmc_diagnostics"]["set_b"]["split_rhat_max"])),
        ("1A_h1a_union", str(p4a["set_b_h1_verdicts"]["1A_HNSCC_Pure"]["p_setB_h1a_union"])),
        ("1B_h1a_union", str(p4a["set_b_h1_verdicts"]["1B_HNSCC_Hybrid"]["p_setB_h1a_union"])),
        ("1A_tau_only", str(p4a["set_b_h1_verdicts"]["1A_HNSCC_Pure"]["secondary_p_h1b_tau_only"])),
        ("3_PROSTATE_tau_only", str(p4a["set_b_h1_verdicts"]["3_PROSTATE"]["secondary_p_h1b_tau_only"])),  # noqa: E501
        ("h4_1A_iut", f"{p4b['sites']['1A_HNSCC_Pure']['iut']['log10_p_iut_display']:.4f}"),
        ("h4_2A_iut", f"{p4b['sites']['2A_NSCLC_Belderbos_RT']['iut']['log10_p_iut_display']:.4f}"),
        ("h4_3_iut", f"{p4b['sites']['3_PROSTATE']['iut']['log10_p_iut_display']:.4f}"),
        ("h4_4_iut", f"{p4b['sites']['4_GBM']['iut']['log10_p_iut_display']:.4f}"),
        ("h4_1A_dP", f"{p4b['sites']['1A_HNSCC_Pure']['median_delta_p_plus_vs_std']:.6f}"),
        ("h4_3_dP", f"{p4b['sites']['3_PROSTATE']['median_delta_p_plus_vs_std']:.6f}"),
        ("lql_prostate_exp", str(p5["ntcp_and_lql_audits"]["lql_high_dose_oar_audit"]["3_PROSTATE"]["exploratory_gt_8Gy"]["max_abs_delta_ntcp"])),  # noqa: E501
        ("w95_1A", str(p5["ntcp_and_lql_audits"]["w95_5_therapeutic_window"]["1A_HNSCC_Pure"]["best_h1a"]["w95_5_ratio"])),  # noqa: E501
        ("n167_best_h1a_feas", str(p5["geometry_sensitivity"]["openkbp_n167_3oar"]["roles"]["best_h1a"]["feasible_count"])),  # noqa: E501
    ]
    mismatches = [(k, val) for k, val in checks if val not in combined]
    assert not mismatches, f"Green Journal number mismatches: {mismatches}"

    docx_audit = _verify_docx_bundle(gj_dir / "docx")

    return {
        "abstract_words": abs_words,
        "body_words": body_words,
        "highlight_char_lengths": hi_lengths,
        "blinding_clean": True,
        "placeholders_remaining": 0,
        "claims_verified": len(checks),
        "phrases_verified": len(_REQUIRED_PHRASES),
        "sequential_figures": ["1", "2", "3", "4", "5"],
        "sequential_tables": ["1", "2", "3"],
        "sequential_supp_tables": ["S1", "S2", "S3", "S4", "S5"],
        "docx_audit": docx_audit,
    }


def _docx_all_text(doc: Any) -> str:
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    for sec in doc.sections:
        for p in list(sec.header.paragraphs) + list(sec.footer.paragraphs):
            parts.append(p.text)
    return "\n".join(parts)


def _verify_docx_bundle(docx_dir: Path) -> dict[str, Any]:
    names = (
        "01_Cover_Letter.docx",
        "02_Title_Page.docx",
        "03_Highlights.docx",
        "04_Manuscript_Blinded.docx",
        "05_Supplementary_Material_Blinded.docx",
    )
    sizes: dict[str, int] = {}
    for nm in names:
        p = docx_dir / nm
        assert p.is_file() and p.stat().st_size > 1000, f"Missing/empty DOCX: {p}"
        sizes[nm] = p.stat().st_size
        doc = Document(str(p))
        txt = _docx_all_text(doc)
        if nm in ("01_Cover_Letter.docx", "02_Title_Page.docx"):
            assert "https://doi.org/10.5281/zenodo.25137473" in txt, f"Zenodo DOI missing in {nm}"
        if "Blinded" in nm:
            cp = doc.core_properties
            for prop in (cp.author, cp.last_modified_by, cp.comments, cp.subject):
                assert not prop, f"Non-empty core property in {nm}: {prop!r}"
            low = txt.lower()
            found = [s for s in _AUTHOR_STRINGS if s in low]
            assert not found, f"Author-identifying strings in {nm}: {found}"

    # Verify continuous line numbering & double spacing on 04_Manuscript_Blinded.docx
    ms_p = docx_dir / "04_Manuscript_Blinded.docx"
    with zipfile.ZipFile(ms_p) as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    assert "lnNumType" in doc_xml and "continuous" in doc_xml, "Missing continuous line numbering"
    ms_doc = Document(str(ms_p))
    assert ms_doc.styles["Normal"].paragraph_format.line_spacing == 2.0, "Normal not double-spaced"
    return {
        "files_verified": len(sizes),
        "sizes_bytes": sizes,
        "manuscript_continuous_line_numbers": True,
        "manuscript_double_spaced": True,
        "blinded_docx_metadata_and_text_clean": True,
    }


def main() -> int:
    res = verify_green_journal_bundle()
    print("Green Journal bundle verification PASSED:")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
