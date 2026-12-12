"""Phase 1B domain-separated radiobiology registry ingestion and two-tier deduplication."""

from __future__ import annotations

import csv
import io
import json
import math
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rfie.config import REPO_ROOT
from rfie.data.radiobio_schema import (
    dedup_and_write_domains,
    normalize_photon_modality,
    validate_radiobio_record,
)

POLGAR_RED_FLAG_IDS: frozenset[int] = frozenset({51, 65, 70, 87})
_STOREDB_FALLBACK = "10.1038/s41597-022-01653-3"
_ParseOut = tuple[list[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class RadiobioSourceSpec:
    """Upstream radiobiology source metadata and download/format contract."""

    source_id: str
    display_name: str
    canonical_url: str
    doi_or_id: str
    direct_urls: tuple[tuple[str, str], ...]
    expected_format: str


SOURCE_SPECS: tuple[RadiobioSourceSpec, ...] = (
    RadiobioSourceSpec(
        "pide", "PIDE (GSI)",
        "https://www.gsi.de/work/research/biophysics/rad_effect_models/pide_project",
        "GSI_PIDE", (), "CSV: PIDE database.csv.",
    ),
    RadiobioSourceSpec(
        "storedb_hrs_irr", "STOREDB HRS/IRR Collection", "https://www.storedb.org/store_v3/",
        "STOREDB_DATASET1252", (), "XLSX: database_v2.xlsx Database sheet.",
    ),
    RadiobioSourceSpec(
        "clarifi", "CLARIFi mSF2 Database", "https://zenodo.org/records/20710748",
        "10.5281/zenodo.20710748",
        (("CLARIFi.csv", "https://zenodo.org/api/records/20710748/files/CLARIFi.csv/content"),),
        "CSV: mSF2.",
    ),
    RadiobioSourceSpec(
        "matsui_2019", "Matsui et al. (2019) DB", "https://doi.org/10.3390/ijms20174148",
        "10.3390/ijms20174148",
        (("matsui_2019_s1.xlsx", "https://www.mdpi.com/1422-0067/20/17/4148/s1"),),
        "XLSX SD1: SF2/4/6/8.",
    ),
)


def _guarded_download(url: str, dest: Path, timeout_s: float = 20.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "RFIE-Phase1B/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype, data = (resp.headers.get("Content-Type") or "").lower(), resp.read()
    if "text/html" in ctype or data[:15].lstrip().lower().startswith(b"<!doctype html") or not data:
        raise ValueError(f"Invalid or empty response from {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _read_xlsx_rows(xlsx_path: Path) -> list[list[str]]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        sst: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sr = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            sst = ["".join(t.text or "" for t in s.findall(".//m:t", ns)) for s in sr]
        sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet"))
        if not sheets:
            return []
        rows: list[list[str]] = []
        for row_el in ET.fromstring(zf.read(sheets[0])).findall(".//m:row", ns):
            cells: dict[int, str] = {}
            for c_el in row_el.findall("m:c", ns):
                col = 0
                for ch in c_el.attrib.get("r", "A1"):
                    if not ch.isalpha():
                        break
                    col = col * 26 + (ord(ch.upper()) - ord("A") + 1)
                v_el, is_el = c_el.find("m:v", ns), c_el.find("m:is/m:t", ns)
                if v_el is not None and v_el.text is not None:
                    txt = sst[int(v_el.text)] if c_el.attrib.get("t") == "s" else v_el.text
                else:
                    txt = is_el.text or "" if is_el is not None else ""
                cells[max(0, col - 1)] = txt.strip()
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
        return rows


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    sep = "\t" if (path.suffix.lower() in {".tsv", ".txt"} and text[:500].count("\t") > 2) else ","
    return [{(k or "").strip(): (v or "").strip() for k, v in r.items()}
            for r in csv.DictReader(io.StringIO(text), delimiter=sep)]


def _pick(row: Mapping[str, str], *keys: str) -> str | None:
    lmap = {k.lower(): v for k, v in row.items()}
    return next((lmap[k.lower()].strip() for k in keys if lmap.get(k.lower())), None)


def _try_finite(val: str | None) -> float | None:
    if not val or val.strip().lower() in {"na", "n/a", "nan", "none", "null"}:
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def _try_append(
    raw: Mapping[str, Any], *, photon_only: bool, out: list[dict[str, Any]], cnt: dict[str, Any]
) -> None:
    cnt["raw_rows"] += 1
    if photon_only:
        mod = str(raw.get("radiation_modality") or "").strip()
        if not mod or normalize_photon_modality(mod) is None:
            cnt["non_photon_excluded"] += 1
            return
    try:
        out.append(validate_radiobio_record(raw, photon_only=photon_only))
    except ValueError:
        cnt["invalid_rows_rejected"] += 1


def _generic_raw(row: Mapping[str, str], spec: RadiobioSourceSpec) -> dict[str, Any]:
    msf2, is_clar = _pick(row, "msf2"), spec.source_id == "clarifi"
    return {
        "evidence_domain": _pick(row, "evidence_domain", "domain") or "in_vitro",
        "source_registry": spec.source_id,
        "source_doi_or_id": (
            _pick(row, "source_doi_or_id", "doi", "publication_id")
            or (spec.doi_or_id if is_clar else None)
        ),
        "cell_line_or_cohort": _pick(row, "ccle name", "cell_line_or_cohort", "cell_line", "cell"),
        "radiation_modality": (
            _pick(row, "radiation_modality", "modality", "radiation", "ion")
            or ("x-ray" if is_clar else None)
        ),
        "endpoint_type": _pick(row, "endpoint_type") or (
            "clonogenic_msf2" if is_clar else "clonogenic_survival"
        ),
        "dose_gy": _pick(row, "dose_gy", "dose") or (2.0 if (is_clar and msf2) else None),
        "alpha_gy_inv": _pick(row, "alpha_gy_inv", "alpha"),
        "beta_gy_inv2": _pick(row, "beta_gy_inv2", "beta"),
        "surviving_fraction": msf2 or _pick(row, "surviving_fraction", "sf"),
        "raw_metadata_json": json.dumps(row, sort_keys=True),
    }


def _parse_pide(files: Sequence[Path], spec: RadiobioSourceSpec) -> _ParseOut:
    cnt: dict[str, Any] = {
        "raw_rows": 0, "non_photon_excluded": 0, "invalid_rows_rejected": 0,
        "non_photon_columns_discarded": False, "rows_with_ion_columns_stripped": 0,
        "unresolved_photon_reference_rows": 0,
        "unresolved_photon_reference_unique_experiments": 0,
    }
    recs: list[dict[str, Any]] = []
    unspec: set[str] = set()
    for path in (p for p in files if p.suffix.lower() in {".csv", ".tsv", ".txt"}):
        for row in _read_csv_dicts(path):
            if "PhotonRadiation" not in row or ("ax_fit" not in row and "ax_paper" not in row):
                _try_append(_generic_raw(row, spec), photon_only=True, out=recs, cnt=cnt)
                continue
            cnt["non_photon_columns_discarded"] = True
            cnt["rows_with_ion_columns_stripped"] += 1
            ax_f, bx_f = _try_finite(row.get("ax_fit")), _try_finite(row.get("bx_fit"))
            ax_p, bx_p = _try_finite(row.get("ax_paper")), _try_finite(row.get("bx_paper"))
            use_fit = ax_f is not None and bx_f is not None
            alpha, beta = (ax_f, bx_f) if use_fit else (ax_p, bx_p)
            pub_id, pub_name = row.get("#Publication", ""), row.get("PublicationName", "")
            pexp, prad = row.get("#PhotonExp", ""), row.get("PhotonRadiation", "")
            is_unresolved = not prad or prad.lower() in {"na", "n/a"}
            if is_unresolved:
                prad = "unresolved_photon_reference"
                cnt["unresolved_photon_reference_rows"] += 1
                unspec.add(f"{pub_id}:{pexp}:{row.get('Cells', '')}")
            meta = {
                "photon_exp": pexp, "param_source": "pide_fit" if use_fit else "pide_paper",
                "cell_class": row.get("CellClass", ""), "cell_origin": row.get("CellOrigin", ""),
            }
            _try_append({
                "evidence_domain": "in_vitro", "source_registry": spec.source_id,
                "source_doi_or_id": f"pide_pub:{pub_id}:{pub_name}".strip(":"),
                "cell_line_or_cohort": row.get("Cells"), "radiation_modality": prad,
                "endpoint_type": "clonogenic_survival", "alpha_gy_inv": alpha,
                "beta_gy_inv2": beta, "strict_photon_confirmed": not is_unresolved,
                "modality_uncertainty_sensitivity": is_unresolved,
                "raw_metadata_json": json.dumps(meta, sort_keys=True),
            }, photon_only=True, out=recs, cnt=cnt)
    cnt["unresolved_photon_reference_unique_experiments"] = len(unspec)
    return recs, cnt


def _parse_storedb(files: Sequence[Path], spec: RadiobioSourceSpec) -> _ParseOut:
    cnt: dict[str, Any] = {
        "raw_rows": 0, "non_photon_excluded": 0, "invalid_rows_rejected": 0,
        "datasets_total": 0, "datasets_photon": 0, "datasets_non_photon_excluded": 0,
    }
    recs: list[dict[str, Any]] = []
    for path in (p for p in files if p.suffix.lower() == ".xlsx"):
        blocks: list[list[list[str]]] = []
        for r in _read_xlsx_rows(path)[1:]:
            if r and r[0].isdigit() and 1 <= int(r[0]) < 1000:
                blocks.append([r])
            elif blocks and any(r):
                blocks[-1].append(r)
        for blk in blocks:
            cnt["datasets_total"] += 1
            ds_id = int(blk[0][0])
            fb = f"{_STOREDB_FALLBACK}:ds{ds_id}"
            doi = next((r[0] for r in blk if r and "doi" in r[0].lower()), fb)
            cell = next((r[25] for r in blk if len(r) > 25 and r[25]), f"storedb_ds_{ds_id}")
            rad_raw = " | ".join(r[26] for r in blk if len(r) > 26 and r[26])
            is_phot = bool(rad_raw) and normalize_photon_modality(rad_raw) is not None
            cnt["datasets_photon" if is_phot else "datasets_non_photon_excluded"] += 1
            meta = json.dumps({
                "dataset_id": ds_id, "radiation_raw": rad_raw,
                "polgar_red_flag": ds_id in POLGAR_RED_FLAG_IDS,
            }, sort_keys=True)
            for r in (x for x in blk if len(x) > 2):
                if r[1].lower() not in {"", "x", "na"} and r[2].lower() not in {"", "x", "na"}:
                    _try_append({
                        "evidence_domain": "in_vitro", "source_registry": spec.source_id,
                        "source_doi_or_id": doi, "cell_line_or_cohort": cell,
                        "radiation_modality": rad_raw, "raw_metadata_json": meta,
                        "endpoint_type": "hrs_irr_clonogenic_survival",
                        "dose_gy": r[1], "surviving_fraction": r[2],
                    }, photon_only=True, out=recs, cnt=cnt)
    return recs, cnt


def _parse_matsui(files: Sequence[Path], spec: RadiobioSourceSpec) -> _ParseOut:
    cnt: dict[str, Any] = {"raw_rows": 0, "non_photon_excluded": 0, "invalid_rows_rejected": 0}
    recs: list[dict[str, Any]] = []
    for path in (p for p in files if p.suffix.lower() in {".xlsx", ".csv", ".tsv"}):
        if path.suffix.lower() != ".xlsx":
            rows = _read_csv_dicts(path)
        else:
            rr = _read_xlsx_rows(path)
            hi = next((i for i, r in enumerate(rr) if r and r[0].lower() == "cell line"), None)
            rows = [] if hi is None else [
                {rr[hi][i].strip(): (r[i] if i < len(r) else "")
                 for i in range(len(rr[hi])) if rr[hi][i].strip()}
                for r in rr[hi + 1 :] if any(r)
            ]
        for row in rows:
            pm = _pick(row, "pmid", "source_doi_or_id")
            cit = f"pmid:{pm}" if (pm and not pm.startswith("10.")) else (pm or spec.doi_or_id)
            emitted = False
            for col in ("SF2", "SF4", "SF6", "SF8"):
                sf_v = (row.get(col) or "").strip()
                if col in row and sf_v and sf_v.lower() not in {"na", "nan", "none"}:
                    emitted = True
                    _try_append({
                        "evidence_domain": "in_vitro", "source_registry": spec.source_id,
                        "source_doi_or_id": cit, "endpoint_type": "clonogenic_survival",
                        "cell_line_or_cohort": _pick(row, "cell line", "cell_line"),
                        "radiation_modality": _pick(row, "radiation type", "radiation_modality"),
                        "dose_gy": float(col[2:]), "surviving_fraction": sf_v,
                        "raw_metadata_json": json.dumps(
                            {"data_source": row.get("Data Source", "")}
                        ),
                        "dose_rate_gy_min": _pick(row, "dose rate (gy/min)", "dose_rate_gy_min"),
                    }, photon_only=True, out=recs, cnt=cnt)
            if not emitted:
                cnt["raw_rows"] += 1
                cnt["invalid_rows_rejected"] += 1
    return recs, cnt


def _parse_clarifi(files: Sequence[Path], spec: RadiobioSourceSpec) -> _ParseOut:
    cnt: dict[str, Any] = {"raw_rows": 0, "non_photon_excluded": 0, "invalid_rows_rejected": 0}
    recs: list[dict[str, Any]] = []
    for path in (x for x in files if x.suffix.lower() in {".csv", ".tsv"}):
        for row in _read_csv_dicts(path):
            _try_append(_generic_raw(row, spec), photon_only=False, out=recs, cnt=cnt)
    return recs, cnt


_PARSERS = {
    "pide": _parse_pide, "storedb_hrs_irr": _parse_storedb,
    "matsui_2019": _parse_matsui, "clarifi": _parse_clarifi,
}


def ingest_radiobio_registries(
    *, raw_root: Path | None = None, processed_root: Path | None = None, allow_network: bool = True
) -> dict[str, Any]:
    """Ingest all 4 radiobiology registries with strict domain isolation and 2-tier dedup."""
    raw_base = raw_root or (REPO_ROOT / "data" / "raw" / "radiobio")
    proc_base = processed_root or (REPO_ROOT / "data" / "processed" / "radiobio")
    all_records, source_audits, manual_entries = [], {}, []
    for spec in SOURCE_SPECS:
        src_dir = raw_base / spec.source_id
        local = sorted(p for p in src_dir.iterdir() if p.is_file()) if src_dir.is_dir() else []
        dl_errs: list[str] = []
        if not local and allow_network and spec.direct_urls:
            for fname, url in spec.direct_urls:
                try:
                    _guarded_download(url, src_dir / fname)
                except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                    dl_errs.append(f"{url} -> {exc}")
            local = sorted(p for p in src_dir.iterdir() if p.is_file()) if src_dir.is_dir() else []
        if not local:
            reason = "; ".join(dl_errs) if dl_errs else "Auth required or local files absent"
            source_audits[spec.source_id] = {
                "status": "MANUAL_DOWNLOAD_REQUIRED", "files": [], "raw_rows": 0,
                "non_photon_excluded": 0, "invalid_rows_rejected": 0,
                "accepted_rows": 0, "reason": reason,
            }
            manual_entries.append({
                "source_id": spec.source_id, "display_name": spec.display_name,
                "canonical_url": f"{spec.canonical_url} (ID/DOI: {spec.doi_or_id})",
                "failure_reason": reason, "destination_path": f"{src_dir.as_posix()}/",
                "expected_format": spec.expected_format,
            })
            continue
        recs, cnt = _PARSERS[spec.source_id](local, spec)
        all_records.extend(recs)
        source_audits[spec.source_id] = {
            "status": "INGESTED" if recs else "MANUAL_DOWNLOAD_REQUIRED",
            "files": [x.name for x in local], **cnt, "accepted_rows": len(recs),
        }
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "AWAITING_MANUAL_DOWNLOADS" if manual_entries else "COMPLETE",
        "sources": source_audits, "domains": dedup_and_write_domains(all_records, proc_base),
        "manual_download_entries": manual_entries,
    }
