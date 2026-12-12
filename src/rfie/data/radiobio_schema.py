"""Canonical radiobiology schema, photon-only filtering, and two-tier deduplication."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pyarrow as pa
import pyarrow.parquet as pq

VALID_EVIDENCE_DOMAINS: Final[frozenset[str]] = frozenset(
    {"in_vitro", "in_vivo", "human_clinical"}
)

CANONICAL_PHOTON_MODALITIES: Final[frozenset[str]] = frozenset(
    {
        "x-ray", "gamma", "co-60", "cs-137", "co-60/cs-137",
        "photon", "linac", "unresolved_photon_reference",
    }
)

_PHOTON_ALIAS_MAP: Final[dict[str, str]] = {
    "x-ray": "x-ray",
    "x-rays": "x-ray",
    "xray": "x-ray",
    "xrays": "x-ray",
    "x ray": "x-ray",
    "x rays": "x-ray",
    "gamma": "gamma",
    "gamma-ray": "gamma",
    "gamma-rays": "gamma",
    "gamma ray": "gamma",
    "gamma rays": "gamma",
    "co-60": "co-60",
    "co60": "co-60",
    "60co": "co-60",
    "cobalt-60": "co-60",
    "cs-137": "cs-137",
    "cs137": "cs-137",
    "137cs": "cs-137",
    "cesium-137": "cs-137",
    "60co/137cs": "co-60/cs-137",
    "co-60/cs-137": "co-60/cs-137",
    "photon": "photon",
    "photons": "photon",
    "linac": "linac",
    "photon-unspecified-reference": "unresolved_photon_reference",
    "photon_unspecified_reference": "unresolved_photon_reference",
    "unresolved-photon-reference": "unresolved_photon_reference",
    "unresolved_photon_reference": "unresolved_photon_reference",
}

_NON_PHOTON_PATTERN = re.compile(
    r"(?:4he2\+|4he|12c|c-12|c12|20ne|56fe|32p|\u03b1|\u03b2|"
    r"\b(?:ion|ions|proton|protons|carbon|helium|alpha|beta|neon|iron|"
    r"silicon|argon|nitrogen|oxygen|heavy|neutron|neutrons)\b)"
)
_ENERGY_XRAY_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*(?:kvp?|mv)\b")

PARQUET_COLUMNS: Final[tuple[str, ...]] = (
    "record_content_hash", "experiment_identity_key", "evidence_domain", "source_registry",
    "source_doi_or_id", "cell_line_or_cohort", "radiation_modality", "endpoint_type",
    "dose_gy", "time_hours", "alpha_gy_inv", "beta_gy_inv2", "surviving_fraction",
    "dose_rate_gy_min", "strict_photon_confirmed", "modality_uncertainty_sensitivity",
    "raw_metadata_json",
)


def _norm_str(value: Any, field_name: str) -> str:
    text = str(value).strip() if value is not None else ""
    if not text or text.lower() in {"na", "nan", "none", "null"}:
        raise ValueError(f"Missing or empty mandatory field: {field_name}")
    return text


def _opt_finite(value: Any, field_name: str, *, non_negative: bool = False) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "na", "nan", "none", "null"}:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field_name}: {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Non-finite value for {field_name}: {value!r}")
    if non_negative and num < 0.0:
        raise ValueError(f"Negative value for {field_name}: {num}")
    return num


def _norm_id_token(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def normalize_photon_modality(raw_modality: str) -> str | None:
    """Return canonical low-LET photon modality token, or None for ions/beta/neutrons."""
    text = raw_modality.strip().lower().replace("\u03b3", "gamma").replace("_", "-")
    text = re.sub(r"\s+", " ", text)
    if not text or _NON_PHOTON_PATTERN.search(text):
        return None
    if text in _PHOTON_ALIAS_MAP:
        return _PHOTON_ALIAS_MAP[text]
    if "60co" in text and "137cs" in text:
        return "co-60/cs-137"
    if _ENERGY_XRAY_PATTERN.search(text):
        return "x-ray"
    photon_tokens = (
        "60co", "co-60", "137cs", "cs-137", "x-ray", "x ray", "gamma", "linac", "photon"
    )
    for prefix in photon_tokens:
        if prefix in text:
            return _PHOTON_ALIAS_MAP.get(prefix, prefix)
    return None


def compute_experiment_identity_key(record: Mapping[str, Any]) -> str:
    """Compute Protocol C grouping SHA-256 over (domain, doi, cell_line, modality, endpoint)."""
    domain = _norm_str(record.get("evidence_domain"), "evidence_domain").lower()
    if domain not in VALID_EVIDENCE_DOMAINS:
        raise ValueError(f"Unknown evidence_domain: {domain!r}")
    doi_raw = record.get("source_doi_or_id") or record.get("citation_or_doi")
    doi = _norm_id_token(_norm_str(doi_raw, "source_doi_or_id"))
    cohort = _norm_id_token(_norm_str(record.get("cell_line_or_cohort"), "cell_line_or_cohort"))
    modality = _norm_id_token(_norm_str(record.get("radiation_modality"), "radiation_modality"))
    endpoint = _norm_id_token(str(record.get("endpoint_type") or "clonogenic_survival"))
    payload = [domain, doi, cohort, modality, endpoint]
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _qfloat(val: float | None) -> str | None:
    return None if val is None else f"{float(val):.12g}"


def compute_record_content_hash(record: Mapping[str, Any]) -> str:
    """Compute exact content SHA-256 over normalized quantitative payload for exact dedup."""
    payload = {
        "evidence_domain": _norm_str(record.get("evidence_domain"), "evidence_domain").lower(),
        "source_registry": _norm_id_token(
            _norm_str(record.get("source_registry"), "source_registry")
        ),
        "source_doi_or_id": _norm_id_token(
            _norm_str(record.get("source_doi_or_id"), "source_doi_or_id")
        ),
        "cell_line_or_cohort": _norm_id_token(
            _norm_str(record.get("cell_line_or_cohort"), "cell_line_or_cohort")
        ),
        "radiation_modality": _norm_id_token(
            _norm_str(record.get("radiation_modality"), "radiation_modality")
        ),
        "endpoint_type": _norm_id_token(str(record.get("endpoint_type") or "clonogenic_survival")),
        "dose_gy": _qfloat(_opt_finite(record.get("dose_gy"), "dose_gy", non_negative=True)),
        "time_hours": _qfloat(
            _opt_finite(record.get("time_hours"), "time_hours", non_negative=True)
        ),
        "alpha_gy_inv": _qfloat(_opt_finite(record.get("alpha_gy_inv"), "alpha_gy_inv")),
        "beta_gy_inv2": _qfloat(_opt_finite(record.get("beta_gy_inv2"), "beta_gy_inv2")),
        "surviving_fraction": _qfloat(
            _opt_finite(record.get("surviving_fraction"), "surviving_fraction")
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_radiobio_record(
    raw: Mapping[str, Any],
    *,
    photon_only: bool = False,
) -> dict[str, Any]:
    """Validate units, ranges, domain, and modality, returning canonical record dict."""
    domain = _norm_str(raw.get("evidence_domain"), "evidence_domain").lower()
    if domain not in VALID_EVIDENCE_DOMAINS:
        raise ValueError(f"Invalid evidence_domain {domain!r}; expected {VALID_EVIDENCE_DOMAINS}")

    source_registry = _norm_str(raw.get("source_registry"), "source_registry")
    source_doi_or_id = _norm_str(raw.get("source_doi_or_id"), "source_doi_or_id")
    cell_line_or_cohort = _norm_str(raw.get("cell_line_or_cohort"), "cell_line_or_cohort")
    raw_modality = _norm_str(raw.get("radiation_modality"), "radiation_modality")
    if photon_only:
        norm_mod = normalize_photon_modality(raw_modality)
        if norm_mod is None:
            raise ValueError(f"Non-photon modality rejected: {raw_modality!r}")
        radiation_modality = norm_mod
    else:
        radiation_modality = _norm_id_token(raw_modality)

    endpoint_type = _norm_id_token(str(raw.get("endpoint_type") or "clonogenic_survival"))
    dose_gy = _opt_finite(raw.get("dose_gy"), "dose_gy", non_negative=True)
    time_hours = _opt_finite(raw.get("time_hours"), "time_hours", non_negative=True)
    alpha = _opt_finite(raw.get("alpha_gy_inv"), "alpha_gy_inv")
    beta = _opt_finite(raw.get("beta_gy_inv2"), "beta_gy_inv2")
    sf = _opt_finite(raw.get("surviving_fraction"), "surviving_fraction")
    if sf is not None and not (0.0 < sf <= 1.5):
        raise ValueError(f"surviving_fraction must be in (0, 1.5], got {sf}")
    dose_rate = _opt_finite(raw.get("dose_rate_gy_min"), "dose_rate_gy_min", non_negative=True)

    if sf is None and alpha is None and beta is None:
        raise ValueError("Record must contain at least one finite observable (SF, alpha, or beta)")

    raw_meta = raw.get("raw_metadata_json")
    meta_str = raw_meta if isinstance(raw_meta, str) else json.dumps(raw_meta or {}, sort_keys=True)
    is_unresolved = radiation_modality == "unresolved_photon_reference"
    strict_confirmed = (
        bool(raw["strict_photon_confirmed"])
        if "strict_photon_confirmed" in raw
        else (not is_unresolved)
    )
    mod_uncert = (
        bool(raw["modality_uncertainty_sensitivity"])
        if "modality_uncertainty_sensitivity" in raw
        else is_unresolved
    )
    normalized: dict[str, Any] = {
        "evidence_domain": domain,
        "source_registry": source_registry,
        "source_doi_or_id": source_doi_or_id,
        "cell_line_or_cohort": cell_line_or_cohort,
        "radiation_modality": radiation_modality,
        "endpoint_type": endpoint_type,
        "dose_gy": dose_gy,
        "time_hours": time_hours,
        "alpha_gy_inv": alpha,
        "beta_gy_inv2": beta,
        "surviving_fraction": sf,
        "dose_rate_gy_min": dose_rate,
        "strict_photon_confirmed": strict_confirmed,
        "modality_uncertainty_sensitivity": mod_uncert,
        "raw_metadata_json": meta_str,
    }
    normalized["record_content_hash"] = compute_record_content_hash(normalized)
    normalized["experiment_identity_key"] = compute_experiment_identity_key(normalized)
    return normalized


def assert_single_evidence_domain(table_or_records: Any) -> str:
    """Assert a table or sequence contains exactly one valid evidence_domain."""
    if isinstance(table_or_records, pa.Table):
        if "evidence_domain" not in table_or_records.column_names:
            raise ValueError("Missing evidence_domain column in Arrow table")
        domains_raw = table_or_records["evidence_domain"].to_pylist()
    elif isinstance(table_or_records, Mapping):
        if "evidence_domain" not in table_or_records:
            raise ValueError("Missing evidence_domain key in column mapping")
        col = table_or_records["evidence_domain"]
        domains_raw = [col] if isinstance(col, str) else list(col)
    else:
        domains_raw = [r.get("evidence_domain") for r in table_or_records]

    domains = {str(d).strip().lower() for d in domains_raw if d is not None and str(d).strip()}
    if not domains:
        raise ValueError("No valid evidence_domain entries found")
    unknown = domains - VALID_EVIDENCE_DOMAINS
    if unknown:
        raise ValueError(f"Unknown evidence_domain values: {sorted(unknown)}")
    if len(domains) != 1:
        raise ValueError(
            f"Cross-domain pooling prohibited; mixed domains found: {sorted(domains)}"
        )
    return next(iter(domains))


def write_domain_parquet(records: Sequence[Mapping[str, Any]], output_path: Path) -> str:
    """Write validated single-domain records to Parquet and return SHA-256."""
    assert_single_evidence_domain(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("record_content_hash", pa.string()),
            ("experiment_identity_key", pa.string()),
            ("evidence_domain", pa.string()),
            ("source_registry", pa.string()),
            ("source_doi_or_id", pa.string()),
            ("cell_line_or_cohort", pa.string()),
            ("radiation_modality", pa.string()),
            ("endpoint_type", pa.string()),
            ("dose_gy", pa.float64()),
            ("time_hours", pa.float64()),
            ("alpha_gy_inv", pa.float64()),
            ("beta_gy_inv2", pa.float64()),
            ("surviving_fraction", pa.float64()),
            ("dose_rate_gy_min", pa.float64()),
            ("strict_photon_confirmed", pa.bool_()),
            ("modality_uncertainty_sensitivity", pa.bool_()),
            ("raw_metadata_json", pa.string()),
        ]
    )
    cols = {col: [rec.get(col) for rec in records] for col in PARQUET_COLUMNS}
    table = pa.Table.from_pydict(cols, schema=schema)
    pq.write_table(table, str(output_path), compression="snappy")
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def dedup_and_write_domains(
    all_records: Sequence[Mapping[str, Any]], processed_root: Path
) -> dict[str, dict[str, Any]]:
    """Run two-tier deduplication per evidence domain and emit isolated Parquet archives."""
    by_dom: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in all_records:
        by_dom[str(rec["evidence_domain"])].append(rec)
    summary: dict[str, dict[str, Any]] = {}
    for dom in sorted(VALID_EVIDENCE_DOMAINS):
        dom_recs = by_dom.get(dom, [])
        seen: set[str] = set()
        unique: list[Mapping[str, Any]] = []
        dups = 0
        for rec in dom_recs:
            h = str(rec["record_content_hash"])
            if h in seen:
                dups += 1
            else:
                seen.add(h)
                unique.append(rec)
        pq_path = processed_root / f"{dom}_registry.parquet"
        pq_sha = write_domain_parquet(unique, pq_path) if unique else None
        id_keys = {str(r["experiment_identity_key"]) for r in unique}
        summary[dom] = {
            "total_validated_rows": len(dom_recs),
            "exact_content_duplicates_removed": dups,
            "unique_records": len(unique),
            "unique_experiment_identity_keys": len(id_keys),
            "strict_photon_confirmed_unique_records": sum(
                1 for r in unique if r["strict_photon_confirmed"]
            ),
            "unresolved_modality_sensitivity_records": sum(
                1 for r in dom_recs if r["modality_uncertainty_sensitivity"]
            ),
            "unresolved_modality_sensitivity_unique_records": sum(
                1 for r in unique if r["modality_uncertainty_sensitivity"]
            ),
            "parquet_path": pq_path.as_posix() if pq_sha else None,
            "parquet_sha256": pq_sha,
        }
    return summary
