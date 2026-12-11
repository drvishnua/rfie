"""Phase 1A Gate 10: OpenKBP Tier A1 ingestion, contour audit, and baseline S_std summary."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from typing import Any

from rfie.config import AUDIT_DIR, MANIFEST_DIR, REPO_ROOT
from rfie.data.openkbp_ingest import (
    audit_openkbp_cohort,
    build_phase5_3oar_sensitivity_cohort,
)

RAW_REPO_DIR = REPO_ROOT / "data" / "raw" / "openkbp"
TRAIN_PATS_DIR = RAW_REPO_DIR / "provided-data" / "train-pats"
PROCESSED_PARQUET = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
RELEASE_MANIFEST = MANIFEST_DIR / "openkbp_release_manifest.json"
AUDIT_PATH = AUDIT_DIR / "openkbp_ingestion_audit.json"
MANUAL_MANIFEST_PATH = REPO_ROOT / "MANUAL_DOWNLOAD_MANIFEST.md"


def _write_manual_download_manifest(repo_url: str, err_msg: str) -> None:
    content = f"""# Manual Download Manifest — OpenKBP Tier A1 (Gate 10)

Automated download from `{repo_url}` failed on this host.

## Error Detail
```text
{err_msg}
```

## Manual Download Instructions (Training Cases Only)
1. Sparse-clone ONLY `provided-data/train-pats` (`pt_1..pt_200`) into `{RAW_REPO_DIR}`:
   ```bash
   git -c http.sslBackend=openssl clone --depth 1 --filter=blob:none --sparse \
       {repo_url}.git "{RAW_REPO_DIR}"
   cd "{RAW_REPO_DIR}"
   git sparse-checkout set --cone provided-data/train-pats
   ```
2. Do **NOT** download or inspect `provided-data/validation-pats` or `provided-data/test-pats`.
3. Re-run `python scripts/run_phase1_openkbp_gate10.py`.
"""
    MANUAL_MANIFEST_PATH.write_text(content, encoding="utf-8")


def _ensure_openkbp_train_pats(repo_url: str) -> str:
    if not TRAIN_PATS_DIR.exists():
        RAW_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                [
                    "git",
                    "-c",
                    "http.sslBackend=openssl",
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    f"{repo_url}.git",
                    str(RAW_REPO_DIR),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                ["git", "sparse-checkout", "set", "--cone", "provided-data/train-pats"],
                cwd=str(RAW_REPO_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            err = exc.stderr or exc.stdout or str(exc)
            _write_manual_download_manifest(repo_url, err)
            raise RuntimeError(
                f"OpenKBP download failed; wrote {MANUAL_MANIFEST_PATH}"
            ) from exc

    sha_res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(RAW_REPO_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return sha_res.stdout.strip()


def verify_sha256_continuity(actual_sha: str, expected_sha: str) -> bool:
    """Verify exact SHA-256 continuity against manifest-locked expected hash."""
    return actual_sha.strip().lower() == expected_sha.strip().lower()


def main() -> int:
    """Download train-pats if absent, run Gate 10 + Phase 5 3-OAR audit, and emit JSON."""
    release_meta = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    repo_url = str(release_meta["repository_url"])
    prereg_min = int(release_meta["preregistered_min_eligible_required"])
    dev_meta = release_meta["post_registration_deviation"]
    dev_id = str(dev_meta["deviation_addendum_id"])
    eff_min = int(dev_meta["effective_min_eligible_required"])
    expected_primary_sha = str(dev_meta["expected_primary_parquet_sha256"])
    p5_cfg = dev_meta["phase5_sensitivity_3oar_cohort"]
    p5_parquet = REPO_ROOT / str(p5_cfg["output_parquet"])
    p5_min = int(p5_cfg["min_eligible_required"])
    expected_p5_sha = str(p5_cfg["expected_parquet_sha256"])

    try:
        git_sha = _ensure_openkbp_train_pats(repo_url)
    except RuntimeError as exc:
        print(str(exc))
        return 1

    reg_csv = MANIFEST_DIR / "clinical_ntcp_registry.csv"
    audit_core = audit_openkbp_cohort(
        TRAIN_PATS_DIR, PROCESSED_PARQUET, registry_csv_path=reg_csv, min_eligible=eff_min
    )
    primary_sha = str(audit_core["processed_artifact_sha256"])
    primary_sha_ok = verify_sha256_continuity(primary_sha, expected_primary_sha)

    p5_res = build_phase5_3oar_sensitivity_cohort(
        TRAIN_PATS_DIR,
        p5_parquet,
        primary_eligible_case_ids=audit_core["eligible_case_ids"],
        registry_csv_path=reg_csv,
        min_eligible=p5_min,
    )
    p5_sha = str(p5_res["processed_artifact_sha256"])
    phase5_sha_ok = verify_sha256_continuity(p5_sha, expected_p5_sha)

    prereg_pass = bool(audit_core["n_eligible"] >= prereg_min)
    overall_pass = bool(
        audit_core["gate10_pass"]
        and primary_sha_ok
        and phase5_sha_ok
        and p5_res["sensitivity_gate_pass"]
        and p5_res["primary_is_strict_subset"]
    )

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repo_url": repo_url,
        "git_head_sha": git_sha,
        **audit_core,
        "expected_primary_parquet_sha256": expected_primary_sha,
        "primary_sha256_continuity_verified": primary_sha_ok,
        "preregistered_min_eligible_required": prereg_min,
        "preregistered_gate10_pass": prereg_pass,
        "deviation_addendum_id": dev_id,
        "effective_min_eligible_required": eff_min,
        "gate10_pass": overall_pass,
        "phase5_3oar_sensitivity": {
            "n_eligible": p5_res["n_eligible"],
            "n_excluded": p5_res["n_excluded"],
            "min_eligible_required": p5_res["min_eligible_required"],
            "sensitivity_gate_pass": p5_res["sensitivity_gate_pass"],
            "exclusion_tallies": p5_res["exclusion_tallies"],
            "eligible_case_ids": p5_res["eligible_case_ids"],
            "primary_is_strict_subset": p5_res["primary_is_strict_subset"],
            "processed_artifact_path": p5_res["processed_artifact_path"],
            "processed_artifact_sha256": p5_sha,
            "expected_parquet_sha256": expected_p5_sha,
            "phase5_sha256_continuity_verified": phase5_sha_ok,
            "baseline_s_std_3oar_feasibility_summary": p5_res[
                "baseline_s_std_3oar_feasibility_summary"
            ],
        },
    }

    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"OpenKBP Gate 10 ({dev_id}) | git={git_sha[:12]} | inspected=200 | "
        f"primary_4oar={payload['n_eligible']}/{eff_min} (prereg={prereg_min}, pass={prereg_pass}) "
        f"| phase5_3oar={p5_res['n_eligible']}/{p5_min} | gate10_pass={overall_pass}"
    )
    print(f"Exclusion tally (4-OAR): {payload['exclusion_reason_tally']}")
    print(f"Exclusion tally (3-OAR): {p5_res['exclusion_tallies']}")
    print(f"Wrote {AUDIT_PATH}")

    if not primary_sha_ok:
        print(
            "HARD FAILURE (Primary SHA-256 continuity drift): "
            f"actual={primary_sha} != expected={expected_primary_sha}"
        )
    if not phase5_sha_ok:
        print(
            "HARD FAILURE (Phase 5 3-OAR SHA-256 continuity drift): "
            f"actual={p5_sha} != expected={expected_p5_sha}"
        )

    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
