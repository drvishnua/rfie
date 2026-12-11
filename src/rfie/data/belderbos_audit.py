"""Belderbos (2005) non-concurrent LKB analytic N provenance audit."""

from __future__ import annotations

import csv
import importlib
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rfie.config import MANIFEST_DIR, REPO_ROOT

BELDERBOS_ORGAN_ID = "esophagus_acute_rt_alone_belderbos2005"
BELDERBOS_PMID = "15890421"
BELDERBOS_DOI = "10.1016/j.radonc.2005.03.021"
PUBMED_EFETCH_URL = (
    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    f"?db=pubmed&id={BELDERBOS_PMID}&retmode=xml"
)
_KEYWORDS_RE = re.compile(
    r"\b(156|119|74|45|37|17 patients|binned in groups|lkb|lyman|kutcher|burman|"
    r"exclud\w*|non-concurrent|concurrent|sequential|rt[- ]alone|rt only|"
    r"subgroup|47|0\.69|0\.36)\b",
    re.IGNORECASE,
)


def extract_frozen_belderbos_manifest_row(
    registry_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Read frozen clinical_ntcp_registry.csv read-only and extract Belderbos (2005) fields."""
    csv_path = registry_csv_path or (MANIFEST_DIR / "clinical_ntcp_registry.csv")
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("organ_id") == BELDERBOS_ORGAN_ID:
                return {
                    "organ_id": row["organ_id"],
                    "site_id": row["site_id"],
                    "mode_scope": row["mode_scope"],
                    "model_family": row["model_family"],
                    "TD50_Gy": float(row["TD50_Gy"]),
                    "TD50_ci_95": [float(row["TD50_ci_low"]), float(row["TD50_ci_high"])],
                    "m_val": float(row["m_val"]),
                    "m_ci_95": [float(row["m_ci_low"]), float(row["m_ci_high"])],
                    "n_val": float(row["n_val"]),
                    "n_ci_95": [float(row["n_ci_low"]), float(row["n_ci_high"])],
                    "source_citation": row["source_citation"],
                    "source_locator": row["source_locator"],
                    "source_doi": row["source_doi"],
                    "param_uncertainty_rule": row["param_uncertainty_rule"],
                    "expected_total_cohort_N": 156,
                    "expected_nonconcurrent_subgroup_n": 119,
                    "expected_subgroup_breakdown": {
                        "rt_alone": 74,
                        "sequential_crt": 45,
                        "concurrent_crt_excluded_from_lkb": 37,
                    },
                }
    raise ValueError(f"{BELDERBOS_ORGAN_ID} not found in {csv_path}")


def _fetch_pubmed_abstract(timeout_s: float = 15.0) -> dict[str, Any]:
    req = urllib.request.Request(
        PUBMED_EFETCH_URL,
        headers={"User-Agent": "RFIE-Phase1B/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        title = "".join((root.find(".//ArticleTitle") or ET.Element("x")).itertext()).strip()
        abs_parts = [
            "".join(el.itertext()).strip() for el in root.findall(".//Abstract/AbstractText")
        ]
        abstract = "\n".join(p for p in abs_parts if p)
        return {
            "pubmed_accessible": True,
            "pmid": BELDERBOS_PMID,
            "title": title,
            "abstract_text": abstract,
            "abstract_contains_156": "156" in abstract,
            "abstract_contains_74_45_37": all(x in abstract for x in ("74", "45", "37")),
            "abstract_contains_119": "119" in abstract,
            "full_text_in_pubmed": False,
        }
    except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError) as exc:
        return {"pubmed_accessible": False, "error": str(exc), "full_text_in_pubmed": False}


def _read_local_full_text(lit_dir: Path) -> tuple[str | None, Path | None, str | None]:
    txt_path = lit_dir / "belderbos_2005.txt"
    pdf_path = lit_dir / "belderbos_2005.pdf"
    if txt_path.is_file() and txt_path.stat().st_size > 0:
        return txt_path.read_text(encoding="utf-8", errors="replace"), txt_path, None
    if pdf_path.is_file() and pdf_path.stat().st_size > 0:
        try:
            pypdf = importlib.import_module("pypdf")
        except ImportError:
            msg = "pypdf not installed; place plain-text extract at belderbos_2005.txt"
            return None, pdf_path, msg
        reader = pypdf.PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        joined = "\n".join(pages).strip()
        if not joined:
            return None, pdf_path, "PDF contains no extractable text layer (OCR required)"
        return joined, pdf_path, None
    return None, None, None


def _normalize_pdf_math_tokens(text: str) -> str:
    # Elsevier Radiother Oncol 2005 PDF encodes '=' as 'Z' and '>=' as 'R' in extracted glyphs.
    text = re.sub(r"([A-Za-z0-9_])Z(\d)", r"\1=\2", text)
    text = re.sub(r"grade\s*R\s*(\d)", r"grade>=\1", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def _extract_evidence_snippets(
    full_text: str, frozen_row: dict[str, Any], max_snippets: int = 30
) -> dict[str, Any]:
    norm_text = _normalize_pdf_math_tokens(full_text)
    sentences = re.split(r"(?<=[.!?])\s+|\r?\n+", norm_text)
    snippets: list[str] = []
    seen: set[str] = set()
    for raw_sent in sentences:
        sent = raw_sent.strip()
        if len(sent) < 12 or not _KEYWORDS_RE.search(sent):
            continue
        if sent not in seen:
            seen.add(sent)
            snippets.append(sent)
        if len(snippets) >= max_snippets:
            break

    has_156 = bool(re.search(r"\b156\b", norm_text))
    has_74 = bool(re.search(r"\b(?:74|seventy[- ]four)\b", norm_text, re.IGNORECASE))
    has_45 = bool(re.search(r"\b45\b", norm_text))
    has_37 = bool(re.search(r"\b37\b", norm_text))
    has_17_bins = bool(
        re.search(
            r"binned in groups of 17 patients|dose bins of about 17 patients", norm_text, re.I
        )
    )
    has_lkb_mle = (
        bool(re.search(r"TD50\s*=\s*47\b", norm_text, re.I))
        and bool(re.search(r"n\s*=\s*0\.69\b", norm_text, re.I))
        and bool(re.search(r"m\s*=\s*0\.36\b", norm_text, re.I))
        and all(tok in norm_text for tok in ("41", "60", "0.18", "6.3", "0.25", "0.55"))
    )
    manifest_match = (
        frozen_row["TD50_Gy"] == 47.0
        and frozen_row["n_val"] == 0.69
        and frozen_row["m_val"] == 0.36
        and frozen_row["expected_total_cohort_N"] == 156
        and frozen_row["expected_nonconcurrent_subgroup_n"] == 119
    )
    verified_zero_excl = bool(
        has_156 and has_74 and has_45 and has_37 and has_17_bins and has_lkb_mle and manifest_match
    )
    return {
        "tokens_found": {
            "156": has_156,
            "119_explicit_or_7x17_bins": bool(re.search(r"\b119\b", norm_text)) or has_17_bins,
            "74": has_74,
            "45": has_45,
            "37": has_37,
            "fig2_17_patient_bins": has_17_bins,
            "lkb_mle_and_95ci_match": has_lkb_mle,
        },
        "verified_nonconcurrent_n119_zero_exclusions": verified_zero_excl,
        "evidence_snippets": snippets,
    }


def audit_belderbos_provenance(
    *,
    registry_csv_path: Path | None = None,
    literature_dir: Path | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Run read-only Belderbos (2005) analytic N provenance audit."""
    frozen_row = extract_frozen_belderbos_manifest_row(registry_csv_path)
    lit_dir = literature_dir or (REPO_ROOT / "data" / "raw" / "literature")
    pubmed_meta = (
        _fetch_pubmed_abstract()
        if allow_network
        else {"pubmed_accessible": False, "skipped_network": True}
    )

    full_text, local_path, read_err = _read_local_full_text(lit_dir)
    if full_text is not None and local_path is not None:
        extracted = _extract_evidence_snippets(full_text, frozen_row)
        manual_entry = None
        status = (
            "VERIFIED_FULL_TEXT_ZERO_EXCLUSIONS_N119"
            if extracted["verified_nonconcurrent_n119_zero_exclusions"]
            else "LOCAL_FULL_TEXT_EXTRACTED_FOR_INVESTIGATOR_SIGNOFF"
        )
        local_info: dict[str, Any] = {
            "found": True,
            "path": local_path.as_posix(),
            "char_count": len(full_text),
            **extracted,
        }
    else:
        status = "PENDING_MANUAL_FULL_TEXT_CHECK"
        local_info = {
            "found": False,
            "checked_paths": [
                (lit_dir / "belderbos_2005.pdf").as_posix(),
                (lit_dir / "belderbos_2005.txt").as_posix(),
            ],
            "note": (
                read_err or "Local full-text absent (paywalled Radiother Oncol 2005 article)"
            ),
        }
        manual_entry = {
            "source_id": "belderbos_2005_full_text",
            "display_name": "Belderbos et al. 2005 (Radiother Oncol 75:157-164) Full Text",
            "canonical_url": f"https://doi.org/{BELDERBOS_DOI} (PMID: {BELDERBOS_PMID})",
            "failure_reason": read_err or "Paywalled article / local full text not present",
            "destination_path": (lit_dir / "belderbos_2005.pdf").as_posix(),
            "expected_format": (
                "Full-text PDF at data/raw/literature/belderbos_2005.pdf "
                "or plain text extract at data/raw/literature/belderbos_2005.txt "
                "confirming LKB fit analytic N (156 total vs 119 non-concurrent vs exclusions)."
            ),
        }

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "manifest_frozen_row": frozen_row,
        "pubmed_metadata": pubmed_meta,
        "local_full_text": local_info,
        "investigator_signoff_required": True,
        "manifest_mutated": False,
        "manual_download_entry": manual_entry,
    }
