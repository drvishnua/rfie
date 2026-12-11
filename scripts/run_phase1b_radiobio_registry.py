"""Phase 1B runner: radiobiology registries, domain Parquets, and Belderbos (2005) audit."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rfie.config import AUDIT_DIR, REPO_ROOT
from rfie.data.belderbos_audit import audit_belderbos_provenance
from rfie.data.radiobio_ingest import ingest_radiobio_registries

RADIOBIO_AUDIT_PATH = AUDIT_DIR / "radiobio_registry_audit.json"
BELDERBOS_AUDIT_PATH = AUDIT_DIR / "belderbos2005_provenance_audit.json"
MANUAL_MANIFEST_PATH = REPO_ROOT / "MANUAL_DOWNLOAD_MANIFEST.md"


def write_manual_download_manifest(
    entries: Sequence[dict[str, Any]],
    output_path: Path = MANUAL_MANIFEST_PATH,
) -> Path | None:
    """Write deterministic manual download instructions when upstream sources cannot be fetched."""
    if not entries:
        return None
    lines = [
        "# Manual Download Manifest — RFIE Phase 1B",
        "",
        f"Generated (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "Zero-fabrication governance halted automated ingestion for the sources below.",
        "Place the requested raw files into the exact git-ignored destination paths below,",
        "then re-run `python scripts/run_phase1b_radiobio_registry.py`.",
        "",
    ]
    for item in entries:
        lines.extend([
            f"## {item['display_name']} (`{item['source_id']}`)",
            f"- **Canonical URL / DOI:** {item['canonical_url']}",
            f"- **Reason:** {item['failure_reason']}",
            f"- **Local Destination Path:** `{item['destination_path']}`",
            f"- **Expected Format / Columns:** {item['expected_format']}",
            "",
        ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_phase1b_pipeline(
    *,
    raw_radiobio_root: Path | None = None,
    processed_radiobio_root: Path | None = None,
    literature_dir: Path | None = None,
    radiobio_audit_path: Path = RADIOBIO_AUDIT_PATH,
    belderbos_audit_path: Path = BELDERBOS_AUDIT_PATH,
    manual_manifest_path: Path = MANUAL_MANIFEST_PATH,
    allow_network: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], Path | None]:
    """Execute Phase 1B ingestion + Belderbos provenance audit and emit JSON/manifest."""
    radiobio_audit = ingest_radiobio_registries(
        raw_root=raw_radiobio_root,
        processed_root=processed_radiobio_root,
        allow_network=allow_network,
    )
    belderbos_audit = audit_belderbos_provenance(
        literature_dir=literature_dir,
        allow_network=allow_network,
    )

    pending_entries: list[dict[str, Any]] = list(radiobio_audit["manual_download_entries"])
    if belderbos_audit.get("manual_download_entry") is not None:
        pending_entries.append(belderbos_audit["manual_download_entry"])

    written_manifest = write_manual_download_manifest(pending_entries, manual_manifest_path)

    radiobio_audit_path.parent.mkdir(parents=True, exist_ok=True)
    radiobio_audit_path.write_text(json.dumps(radiobio_audit, indent=2) + "\n", encoding="utf-8")
    belderbos_audit_path.parent.mkdir(parents=True, exist_ok=True)
    belderbos_audit_path.write_text(json.dumps(belderbos_audit, indent=2) + "\n", encoding="utf-8")
    return radiobio_audit, belderbos_audit, written_manifest


def main() -> int:
    """Run Phase 1B registry ingestion and Belderbos audit, printing status summary."""
    radiobio_audit, belderbos_audit, manifest_path = run_phase1b_pipeline()
    print("=== RFIE Phase 1B Radiobiology Registry Status ===")
    print(f"{'Source':<18} {'Status':<26} {'Raw':>6} {'NonPhot':>8} {'Invalid':>8} {'Accepted':>8}")
    for sid, info in radiobio_audit["sources"].items():
        print(
            f"{sid:<18} {info['status']:<26} {info['raw_rows']:>6} "
            f"{info['non_photon_excluded']:>8} {info['invalid_rows_rejected']:>8} "
            f"{info['accepted_rows']:>8}"
        )

    print("\n=== Domain-Separated Parquet Archives ===")
    for dom, dinfo in radiobio_audit["domains"].items():
        print(
            f"{dom:<16} unique={dinfo['unique_records']} | "
            f"exp_keys={dinfo['unique_experiment_identity_keys']} | "
            f"dups_removed={dinfo['exact_content_duplicates_removed']} | "
            f"sha256={dinfo['parquet_sha256']}"
        )

    print(f"\n=== Belderbos (2005) Audit: {belderbos_audit['status']} ===")
    phase1b_state = (
        "COMPLETE"
        if (radiobio_audit["overall_status"] == "COMPLETE" and manifest_path is None)
        else "AWAITING_MANUAL_DOWNLOADS"
    )
    print(f"Phase 1B Overall State: {phase1b_state}")
    if manifest_path is not None:
        print(f"Manual Download Manifest: {manifest_path}")
    print(f"Wrote {RADIOBIO_AUDIT_PATH} and {BELDERBOS_AUDIT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
