# ruff: noqa: RUF001
"""Hardened v2.0.1 pre-submission verifier for Green Journal DOCX bundle.

Enforces <=6 combined main visual items (4 main figures + 2 main tables), zero software/code
strings in clinical files, zero blanket OpenKBP CC-BY-4.0 / Hoeffding / 2,853-dated claims,
strict <=3,000 body words, zero unexpanded Abstract acronyms, blinding, & 9x 300-dpi figures.
"""

from __future__ import annotations

import argparse
import hashlib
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
    "Python 3.14", "PyTorch CUDA", "Hoeffding",
    "clinician-blinded", "Clinician-blinded", "clinicians blinded",
    "NOT derived from TCIA", "not derived from TCIA",
    "remains largely untested", "cleanly reproduces clinical",
    "cleanly reproducing clinical", "whole-body computed tomography",
    "synthetic patients", "Clinical takeaway", "stayed 2.05%",
    "predates merging", "immune-cell dose",
)
_BANNED_SUPP_IDS = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_STALE_V1_NUMBERS = ("11.83%", "12.64%", "33.25%", "47.25 Gy", "0.1065", "0.1558")
_BLIND_FORBIDDEN = (
    "Vishnu", "Alagarsamy", "Yuvalakshmi", "Ilango", "drvishnu",
    "0009-0006-1420-9042", "0009-0003-1576-1988", "Chennai", "Tamil Nadu",
    "Title Page", "github.com/drvishnua",
)
_ALLOWED_PLAIN_CAPS = {"DNA", "RNA", "MR", "II", "III", "IV", "MU"}


def _extract_docx_text(path: Path) -> str:
    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def _extract_abstract(ms_text: str) -> str:
    m = re.search(r"Structured Abstract\s*(.*?)\s*(?:Keywords:|Abbreviations:)", ms_text, re.S)
    if not m:
        return ""
    body = re.sub(r"\b(Background and purpose|Materials and methods|Results|Conclusion):\s*", "", m.group(1))  # noqa: E501
    return " ".join(body.split())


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
    defined = set(re.findall(r"[\(\[]([A-Z][A-Z0-9]{1,6})[\)\]]", abs_text))
    found = set(re.findall(r"\b([A-Z]{2,6})\b", abs_text))
    return sorted(a for a in found if a not in defined and a not in _ALLOWED_PLAIN_CAPS)


def _check_tokens(text: str, tokens: tuple[str, ...]) -> list[str]:
    return [tok for tok in tokens if tok in text]


def _check_sequential_citations(ms_md_path: Path) -> tuple[bool, dict[str, Any]]:
    """Assert strict monotonic first-appearance order 1..N with zero gaps or uncited refs."""
    txt = ms_md_path.read_text(encoding="utf-8")
    if "## References" not in txt:
        return False, {"error": "missing_references_section"}
    body, refs_sec = txt.split("## References", 1)
    ref_ids = [int(m.group(1)) for m in re.finditer(r"^\[(\d+)\]\s+", refs_sec, re.M)]
    cite_re = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
    seen: list[int] = []
    seen_set: set[int] = set()
    for m in cite_re.finditer(body):
        for part in m.group(1).split(","):
            part = part.strip()
            rm = re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part)
            nums = range(int(rm.group(1)), int(rm.group(2)) + 1) if rm else (int(part),)
            for n in nums:
                if n not in seen_set:
                    seen_set.add(n)
                    seen.append(n)
    expected = list(range(1, len(ref_ids) + 1))
    ok = (ref_ids == expected) and (seen == expected)
    return ok, {"n_refs": len(ref_ids), "first_seen_order_ok": seen == expected, "ref_list_ok": ref_ids == expected}  # noqa: E501


def _check_freeze_manifest(*, allow_absent_f14_inputs: bool = False) -> tuple[bool, dict[str, Any]]:
    """Verify exact bytes, SHA-256, Git-tracking counts & F-14 input hashes."""
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from l2_freeze_helpers import (
        classify_git_tracking,
        validate_f14_invariance_csv,
        verify_freeze_provenance_hashes,
    )

    fp = REPO_ROOT / "audits" / "level2" / "l2_results_freeze_manifest.json"
    if not fp.is_file():
        return False, {"mismatches": ["missing_l2_results_freeze_manifest.json"]}
    man: dict[str, Any] = json.loads(fp.read_text(encoding="utf-8"))
    files_map: dict[str, Any] = man.get("files", {})
    bad: list[str] = []
    for rel, meta in files_map.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            bad.append(f"missing:{rel}")
            continue
        raw = p.read_bytes()
        if len(raw) != int(meta["bytes"]) or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            bad.append(f"mismatch:{rel}")
    tracked_live, ignored_live, untracked_live = classify_git_tracking(list(files_map), REPO_ROOT)
    frozen_cnt = man.get("complete_frozen_artifact_count")
    tracked_cnt = man.get("git_tracked_artifact_count")
    ignored_man = sorted(man.get("git_ignored_external_artifacts", []))
    counts_ok = (
        frozen_cnt == 18 and len(files_map) == 18
        and tracked_cnt == len(tracked_live) and ignored_man == ignored_live
        and not untracked_live and "complete_tracked_file_count" not in man
    )
    f14_ok, f14_d = validate_f14_invariance_csv(
        REPO_ROOT / "audits" / "level2" / "l2_f14_baseline_repair_invariance_audit.json",
        REPO_ROOT, require_inputs=not allow_absent_f14_inputs,
    )
    prov_ok, prov_bad = verify_freeze_provenance_hashes(man, REPO_ROOT)
    return (counts_ok and not bad and f14_ok and prov_ok), {
        "mismatches": bad, "complete_frozen_artifact_count": frozen_cnt,
        "git_tracked_artifact_count": tracked_cnt, "git_tracked_live_count": len(tracked_live),
        "git_ignored_external_count": len(ignored_man),
        "git_untracked_or_missing_count": len(untracked_live),
        "git_tracking_counts_ok": counts_ok, "f14_candidate_csv_ok": f14_ok,
        "f14_validation_status": f14_d.get("status"),
        "f14_input_hashes_verified_count": f14_d.get("input_hashes_verified_count"),
        "f14_missing_inputs": f14_d.get("missing_inputs", []),
        "f14_mismatched_inputs": f14_d.get("mismatched_inputs", []),
        "f14_flipped_rows": f14_d.get("flipped_rows", []),
        "provenance_hashes_ok": prov_ok, "provenance_hash_mismatches": prov_bad,
    }


def _check_figures() -> tuple[bool, list[str]]:
    stems = (
        "fig1_study_design_and_data_flow",
        "fig2_winning_vs_losing_schedules",
        "fig3_calibration_and_adaptive_outcomes",
        "fig4_cell_cycle_sensitivity_and_guardrails",
        "supp_s1_winning_schedule_calendars",
        "supp_s2_exhaustive_feasibility_landscapes",
        "supp_s3_adaptive_actions_and_rho_event",
        "supp_s4_portpy_edic_scaling",
        "supp_s5_openkbp_n167_and_convex_qp",
    )
    missing: list[str] = []
    optional_vec: dict[str, list[str]] = {"missing_svg": [], "missing_eps": []}
    for stem in stems:
        png_p, pdf_p = _FIGS / f"{stem}.png", _FIGS / f"{stem}.pdf"
        svg_p, eps_p = _FIGS / f"{stem}.svg", _FIGS / f"{stem}.eps"
        if not (png_p.is_file() and pdf_p.is_file()):
            missing.append(stem)
            continue
        if pdf_p.stat().st_size == 0:
            missing.append(f"{stem}_empty_pdf")
            continue
        if not svg_p.is_file():
            optional_vec["missing_svg"].append(stem)
        if not eps_p.is_file():
            optional_vec["missing_eps"].append(stem)
        with Image.open(png_p) as im:
            dpi = im.info.get("dpi", (0, 0))
            if min(float(dpi[0]), float(dpi[1])) < 299.0:
                missing.append(f"{stem}_dpi_{dpi}")
    return len(missing) == 0, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-absent-f14-inputs", action="store_true")
    args = ap.parse_args()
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
    n_main_tables = len(Document(str(ms_p)).tables)
    n_main_figs = sum(1 for p in _FIGS.glob("fig[1-9]_*.png"))
    combined_visuals = n_main_tables + n_main_figs

    hl_doc = Document(str(hl_p))
    hl_bullets = [p.text.strip() for p in hl_doc.paragraphs if p.text.strip() and p.text.strip() != "Highlights"]  # noqa: E501
    hl_lens = [len(b) for b in hl_bullets]

    latex_hits = len(re.findall(r"\\(?:alpha|beta|tau|rho|mu|lambda|frac|sum|prod|hat|Delta|mathrm|text)\b", ms_t + sp_t))  # noqa: E501
    bold_hits = (cov_t + tp_t + hl_t + ms_t + sp_t).count("**")
    banned_hits = {
        "cover": _check_tokens(cov_t, _BANNED_CLINICAL_TOKENS),
        "highlights": _check_tokens(hl_t, _BANNED_CLINICAL_TOKENS),
        "manuscript": _check_tokens(ms_t, _BANNED_CLINICAL_TOKENS),
        "supplement_repo_ids": _check_tokens(sp_t, _BANNED_SUPP_IDS),
    }
    bad_claims = {
        "openkbp_ccby40_blanket": bool(re.search(r"OpenKBP[^.\n]{0,80}CC[- ]BY[- ]4\.0", cov_t + tp_t + ms_t + sp_t)),  # noqa: E501
        "not_derived_from_tcia": bool(re.search(r"not\s+derived\s+from\s+TCIA", cov_t + tp_t + ms_t + sp_t, re.I)),  # noqa: E501
        "clinician_blinded_phrase": bool(re.search(r"clinicians?\s*-?\s*blinded", cov_t + tp_t + hl_t + ms_t + sp_t, re.I)),  # noqa: E501
        "all_2853_dated_claim": bool(re.search(r"2,853[^.\n]{0,40}100%", ms_t + cov_t)),
    }
    stale_hits = _check_tokens(ms_t + hl_t + cov_t + sp_t, _STALE_V1_NUMBERS)
    blind_hits = {
        "manuscript": _check_tokens(ms_t, _BLIND_FORBIDDEN),
        "supplement": _check_tokens(sp_t, _BLIND_FORBIDDEN),
    }
    meta_ok = all(
        (not Document(str(bp)).core_properties.author and not Document(str(bp)).core_properties.last_modified_by and Document(str(bp)).core_properties.created is not None and Document(str(bp)).core_properties.created.year == 2026)  # noqa: E501
        for bp in (hl_p, ms_p, sp_p)
    )
    yuva_ok = "0009-0003-1576-1988" in tp_t and "0009-0003-1576-1988" in cov_t and "0009-0003-1576-1988" not in (ms_t + sp_t)  # noqa: E501

    led = json.loads(_LEDGER.read_text(encoding="utf-8"))
    parity_checks = {
        "153,746": f"{led['vault_grand_total_rows']:,}" in ms_t,
        "2,568": "2,568" in ms_t,
        "79.8%": "79.8%" in ms_t,
        "DAHANCA": "DAHANCA" in ms_t and "0.652" in ms_t and "0.238" in ms_t,
        "0.2010": "+0.2010" in ms_t,
        "0.2467": "+0.2467" in ms_t,
        "0.1997": "+0.1997" in ms_t,
        "20.65%": "20.65%" in ms_t,
        "12.83%": "12.83%" in ms_t,
        "12.93%": "12.93%" in ms_t,
    }
    figs_ok, figs_missing = _check_figures()
    freeze_ok, freeze_info = _check_freeze_manifest(
        allow_absent_f14_inputs=bool(args.allow_absent_f14_inputs),
    )
    seq_ok, seq_info = _check_sequential_citations(_BUNDLE / "04_Manuscript_Blinded.md")

    scorecard: dict[str, Any] = {
        "main_tables": n_main_tables, "main_figures": n_main_figs,
        "main_tables_plus_figures": combined_visuals,
        "docx_abstract_whitespace_words": abs_ws, "docx_abstract_regex_tokens": abs_re,
        "abstract_unexpanded_acronyms": unexp, "docx_body_words": body_words,
        "highlight_count": len(hl_bullets), "highlight_char_lengths": hl_lens,
        "docx_literal_latex_hits": latex_hits, "docx_literal_markdown_bold_hits": bold_hits,
        "banned_clinical_jargon_hits": banned_hits, "bad_claims": bad_claims,
        "stale_v1_number_hits": stale_hits, "blinding_hits": blind_hits,
        "blinding_clean": not any(blind_hits.values()) and meta_ok,
        "yuvalakshmi_orcid_present": yuva_ok,
        "table_ledger_parity_checks": parity_checks,
        "table_ledger_parity": all(parity_checks.values()),
        "sequential_citations_ok": seq_ok, "sequential_citations_detail": seq_info,
        "all_9_figures_pdf_and_png_300dpi": figs_ok,
        "all_9_figures_300dpi": figs_ok, "figures_missing_or_low_dpi": figs_missing,
        "optional_reproducible_svg_count": sum(1 for _ in _FIGS.glob("*.svg")),
        "optional_reproducible_eps_count": sum(1 for _ in _FIGS.glob("*.eps")),
        "docx_metadata_dates_clean": meta_ok,
        "freeze_manifest_18_of_18_ok": freeze_ok,
        "freeze_manifest_mismatches": freeze_info["mismatches"],
        "complete_frozen_artifact_count": freeze_info.get("complete_frozen_artifact_count"),
        "git_tracked_artifact_count": freeze_info.get("git_tracked_artifact_count"),
        "git_ignored_external_count": freeze_info.get("git_ignored_external_count"),
        "git_untracked_or_missing_count": freeze_info.get("git_untracked_or_missing_count"),
        "git_tracking_counts_ok": freeze_info.get("git_tracking_counts_ok"),
        "f14_candidate_csv_ok": freeze_info.get("f14_candidate_csv_ok"),
        "f14_validation_status": freeze_info.get("f14_validation_status"),
        "f14_input_hashes_verified_count": freeze_info.get("f14_input_hashes_verified_count"),
        "f14_missing_inputs": freeze_info.get("f14_missing_inputs"),
        "f14_mismatched_inputs": freeze_info.get("f14_mismatched_inputs"),
        "provenance_hashes_ok": freeze_info.get("provenance_hashes_ok"),
        "provenance_hash_mismatches": freeze_info.get("provenance_hash_mismatches"),
    }
    all_pass = (
        combined_visuals <= 6 and n_main_tables == 2 and n_main_figs == 4
        and abs_ws <= 235 and abs_re <= 248 and not unexp
        and 2400 <= body_words <= 3000
        and len(hl_bullets) == 5 and all(ln <= 85 for ln in hl_lens)
        and latex_hits == 0 and bold_hits == 0
        and not any(banned_hits.values()) and not any(bad_claims.values())
        and not stale_hits and scorecard["blinding_clean"] and yuva_ok
        and scorecard["table_ledger_parity"] and seq_ok and figs_ok and meta_ok
        and freeze_ok and bool(scorecard["provenance_hashes_ok"])
    )
    scorecard["all_checks_pass"] = all_pass
    print(json.dumps(scorecard, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
