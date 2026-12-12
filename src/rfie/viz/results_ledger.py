"""Master programmatic results_summary.json assembler across Phases 1-5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rfie.config import AUDIT_DIR, REPO_ROOT


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_master_results_summary(
    global_sens: dict[str, Any],
    ntcp_lql: dict[str, Any],
    geom_sens: dict[str, Any],
    figure_files: dict[str, list[str]],
) -> dict[str, Any]:
    """Assemble results_summary.json indexing all Phase 1-5 headline numbers & SHA-256s."""
    sources: dict[str, Path] = {
        "openkbp_ingestion_audit": AUDIT_DIR / "openkbp_ingestion_audit.json",
        "radiobio_registry_audit": AUDIT_DIR / "radiobio_registry_audit.json",
        "phase3_tier2_audit": AUDIT_DIR / "phase3_step2_tier2_audit.json",
        "phase4a_stacking_cv": REPO_ROOT / "results" / "phase4" / "phase4a_stacking_and_cv_summary.json",  # noqa: E501
        "phase4a_setB_h1": REPO_ROOT / "results" / "phase4" / "phase4a_h1b_h1a_setB_results.json",
        "phase4b_h4_primary": REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json",  # noqa: E501
        "phase4b_h4_r50": REPO_ROOT / "results" / "phase4" / "phase4b_h4_secondary_outer_r50.json",
    }
    loaded = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in sources.items()}
    source_sha = {k: _lf_sha256(p) for k, p in sources.items()}

    return {
        "protocol_version": "RFIE v3.4.9a",
        "source_artifacts_sha256": source_sha,
        "phase1_data_cohorts": {
            "openkbp_n_eligible_primary": loaded["openkbp_ingestion_audit"]["n_eligible"],
            "openkbp_n_total": loaded["openkbp_ingestion_audit"]["total_training_cases_inspected"],
            "in_vitro_records": loaded["phase4a_stacking_cv"]["bayesian_models"]["n_calibration_points"],  # noqa: E501
        },
        "phase3_optimization": {
            "tier2_elapsed_sec": loaded["phase3_tier2_audit"].get("elapsed_sec"),
            "tier2_configs_summary": loaded["phase3_tier2_audit"].get("configs", {}),
        },
        "phase4a_calibration_and_h1": {
            "mcmc_diagnostics": loaded["phase4a_stacking_cv"]["bayesian_models"]["mcmc_diagnostics"],  # noqa: E501
            "models": loaded["phase4a_stacking_cv"]["bayesian_models"]["models"],
            "set_b_h1_verdicts": loaded["phase4a_setB_h1"],
        },
        "phase4b_h4_adaptive_mpc": {
            "holm": loaded["phase4b_h4_primary"]["holm"],
            "sites": loaded["phase4b_h4_primary"]["sites"],
            "secondary_r50": loaded["phase4b_h4_r50"],
        },
        "phase5_sensitivity_and_viz": {
            "global_sensitivity": global_sens,
            "ntcp_and_lql_audits": ntcp_lql,
            "geometry_sensitivity": geom_sens,
            "figures": figure_files,
        },
    }
