# ruff: noqa: RUF001
"""Hardened automated pre-submission verifier for Level 2 Green Journal DOCX bundle.

Inspects extracted XML text directly from submission_docx/*.docx to verify word counts,
abstract acronym expansion, highlight limits, zero banned jargon / stale v1 numbers,
double-blinding, ORCID placement, metadata timestamps, figure DPI, and ledger parity.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from docx import Document
from PIL import Image

from rfie.config import REPO_ROOT

_BUNDLE = REPO_ROOT / "manuscript" / "green_journal_l2"
_DOCX = _BUNDLE / "submission_docx"
_FIGS = _BUNDLE / "figures"
_LEDGER = REPO_ROOT / "results" / "level2" / "l2_manuscript_ledger.json"

_BANNED_CLINICAL_TOKENS = (
    "v3.4", "v3.4.9a", "v2.0", "Level 2", "Phase 3", "Phase 4", "OSF_Deviation_",
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT",
    "3_PROSTATE", "4_GBM", "S_std", "track_a_", "track_b_", "best_h1a", "h1b_champion",
    "STD_0.80", "NO_SAFE_FEASIBLE_ACTION", "n_boot", "pos_step_frac", "non-clairvoyant",
    "7 Rs", "single-author", "ScheduleVault", ".csv", ".parquet", ".json", ".npz", ".py",
)
_STALE_V1_NUMBERS = ("11.83%", "12.64%", "33.25%", "47.25 Gy", "0.1065", "0.1558")
_BLIND_FORBIDDEN = (
    "Vishnu", "Alagarsamy", "Yuvalakshmi", "Ilango", "drvishnu",
    "0009-0006-1420-9042", "0009-0003-1576-1988", "Chennai", "Tamil Nadu",
    "Title Page", "github.com/drvishnua",
)
_ALLOWED_PLAIN_CAPS = {"DNA", "RNA", "MR", "II", "III", "IV", "MU", "QA", "CT", "RT"}


def _extract_docx_text(path: Path) -> str:
    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def _extract_abstract(ms_text: str) -> str:
    m = re.search(
        r"Structured Abstract\s*(.*?)\s*(?:Keywords:|Abbreviations:)", ms_text, re.S
    )
    if not m:
        return ""
    body = re.sub(
        r"\b(Background and purpose|Materials and methods|Results|Conclusion):\s*",
        "", m.group(1),
    )
    return " ".join(body.split())


def _extract_body_words(ms_text: str) -> int:
    m = re.search(r"1\.\s*Introduction\s*(.*?)\s*(?:Acknowledgements|Declaration of Generative)", ms_text, re.S)  # noqa: E501
    if not m:
        return 0
    chunk = m.group(1)
    # Strip embedded table lines already captured separately by checking paragraphs only.
    return len(chunk.split())


def _extract_body_paragraphs_words(ms_path: Path) -> int:
    doc = Document(str(ms_path))
    in_body = False
    words = 0
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith("1. Introduction"):
            in_body = True
            continue
        if in_body and (t.startswith("Acknowledgements") or t.startswith("Figure Legends")):
            break
        if in_body and not t.startswith("Table "):
            words += len(t.split())
    return words


def _find_unexpanded_abstract_acronyms(abs_text: str) -> list[str]:
    # Acronyms defined via (ACR) or [ACR] anywhere in abstract.
    defined = set(re.findall(r"[\(\[]([A-Z][A-Z0-9]{1,6})[\)\]]", abs_text))
    found = set(re.findall(r"\b([A-Z]{2,6})\b", abs_text))
    # Ignore standard chemical/Roman/unit tokens and any acronym explicitly defined.
    bad = sorted(a for a in found if a not in defined and a not in _ALLOWED_PLAIN_CAPS)
    return bad


def _check_tokens(text: str, tokens: tuple[str, ...]) -> list[str]:
    return [tok for tok in tokens if tok in text]


def _check_figures() -> tuple[bool, list[str]]:
    expected = [f"fig{i}" for i in range(1, 7)] + [f"supp_s{i}" for i in range(1, 5)]
    stems_map = {
        "fig1": "fig1_study_design_and_data_flow",
        "fig2": "fig2_winning_vs_losing_schedules",
        "fig3": "fig3_winning_schedule_calendars",
        "fig4": "fig4_survival_validation_and_open_loop_posterior",
        "fig5": "fig5_weekly_adaptive_outcomes_and_edic",
        "fig6": "fig6_cell_cycle_dose_rate_and_guardrails",
        "supp_s1": "supp_s1_exhaustive_feasibility_landscapes",
        "supp_s2": "supp_s2_adaptive_actions_and_rho_event",
        "supp_s3": "supp_s3_portpy_edic_scaling",
        "supp_s4": "supp_s4_openkbp_n167_and_convex_qp",
    }
    missing: list[str] = []
    for k in expected:
        stem = stems_map[k]
        png_p = _FIGS / f"{stem}.png"
        svg_p = _FIGS / f"{stem}.svg"
        if not png_p.is_file() or not svg_p.is_file():
            missing.append(stem)
            continue
        with Image.open(png_p) as im:
            dpi = im.info.get("dpi", (0, 0))
            if min(float(dpi[0]), float(dpi[1])) < 299.0:
                missing.append(f"{stem}_dpi_{dpi}")
    return len(missing) == 0, missing


def main() -> int:
    cov_p, tp_p = _DOCX / "01_Cover_Letter.docx", _DOCX / "02_Title_Page.docx"
    hl_p, ms_p = _DOCX / "03_Highlights.docx", _DOCX / "04_Manuscript_Blinded.docx"
    sp_p = _DOCX / "05_Supplementary_Material_Blinded.docx"

    cov_t, tp_t = _extract_docx_text(cov_p), _extract_docx_text(tp_p)
    hl_t, ms_t, sp_t = _extract_docx_text(hl_p), _extract_docx_text(ms_p), _extract_docx_text(sp_p)

    abs_t = _extract_abstract(ms_t)
    abs_ws = len(abs_t.split())
    abs_re = len(re.findall(r"[A-Za-z0-9]+(?:[-–][A-Za-z0-9]+)?", abs_t))
    unexp = _find_unexpanded_abstract_acronyms(abs_t)
    body_words = _extract_body_paragraphs_words(ms_p)

    hl_doc = Document(str(hl_p))
    hl_bullets = [p.text.strip() for p in hl_doc.paragraphs if p.text.strip() and p.text.strip() != "Highlights"]  # noqa: E501
    hl_lens = [len(b) for b in hl_bullets]

    latex_hits = len(re.findall(r"\\(?:alpha|beta|tau|rho|mu|lambda|frac|sum|prod|hat|Delta|mathrm|text)\b", ms_t + sp_t))  # noqa: E501
    bold_hits = (cov_t + tp_t + hl_t + ms_t + sp_t).count("**")

    banned_hits = {
        "cover": _check_tokens(cov_t, _BANNED_CLINICAL_TOKENS),
        "highlights": _check_tokens(hl_t, _BANNED_CLINICAL_TOKENS),
        "manuscript": _check_tokens(ms_t, _BANNED_CLINICAL_TOKENS),
    }
    stale_hits = _check_tokens(ms_t + hl_t + cov_t + sp_t, _STALE_V1_NUMBERS)
    blind_hits = {
        "manuscript": _check_tokens(ms_t, _BLIND_FORBIDDEN),
        "supplement": _check_tokens(sp_t, _BLIND_FORBIDDEN),
    }

    # Check author metadata & dates
    meta_ok = True
    for bp in (hl_p, ms_p, sp_p):
        cp = Document(str(bp)).core_properties
        if cp.author or cp.last_modified_by:
            meta_ok = False
        if cp.created is None or cp.created.year != 2026:
            meta_ok = False

    yuva_ok = (
        "0009-0003-1576-1988" in tp_t
        and "0009-0003-1576-1988" in cov_t
        and "0009-0003-1576-1988" not in ms_t
        and "0009-0003-1576-1988" not in sp_t
    )

    # Ledger parity check against frozen JSON
    led = json.loads(_LEDGER.read_text(encoding="utf-8"))
    parity_checks = {
        "153,742": f"{led['vault_grand_total_rows']:,}" in ms_t,
        "2,853": f"{led['phase4a_calibration_summary']['direct_sf_n']:,}" in ms_t,
        "95.6%": "95.6%" in ms_t,
        "80.9%": "80.9%" in ms_t,
        "65.7%": "65.7%" in ms_t,
        "0.1009": "+0.1009" in ms_t,
        "0.0849": "+0.0849" in ms_t,
        "0.1754": "+0.1754" in ms_t,
        "20.65%": "20.65%" in ms_t,
        "12.89%": "12.89%" in ms_t,
        "12.93%": "12.93%" in ms_t,
        "43.1%": "43.1%" in ms_t,
    }
    figs_ok, figs_missing = _check_figures()

    scorecard: dict[str, Any] = {
        "docx_abstract_whitespace_words": abs_ws,
        "docx_abstract_regex_tokens": abs_re,
        "abstract_unexpanded_acronyms": unexp,
        "docx_body_words": body_words,
        "highlight_count": len(hl_bullets),
        "highlight_char_lengths": hl_lens,
        "docx_literal_latex_hits": latex_hits,
        "docx_literal_markdown_bold_hits": bold_hits,
        "banned_clinical_jargon_hits": banned_hits,
        "stale_v1_number_hits": stale_hits,
        "blinding_hits": blind_hits,
        "blinding_clean": not any(blind_hits.values()) and meta_ok,
        "yuvalakshmi_orcid_present": yuva_ok,
        "table_ledger_parity_checks": parity_checks,
        "table_ledger_parity": all(parity_checks.values()),
        "all_10_figures_300dpi": figs_ok,
        "figures_missing_or_low_dpi": figs_missing,
        "docx_metadata_dates_clean": meta_ok,
    }
    all_pass = (
        abs_ws <= 235
        and abs_re <= 248
        and not unexp
        and 2400 <= body_words <= 3500
        and len(hl_bullets) == 5
        and all(ln <= 85 for ln in hl_lens)
        and latex_hits == 0
        and bold_hits == 0
        and not any(banned_hits.values())
        and not stale_hits
        and scorecard["blinding_clean"]
        and yuva_ok
        and scorecard["table_ledger_parity"]
        and figs_ok
        and meta_ok
    )
    scorecard["all_checks_pass"] = all_pass
    print(json.dumps(scorecard, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
