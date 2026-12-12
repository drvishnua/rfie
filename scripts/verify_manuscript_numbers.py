"""Programmatic manuscript number & qualification auditor (Phase 6)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rfie.config import AUDIT_DIR, REPO_ROOT

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_release_reproducibility import run_release_checks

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


def audit_manuscript_and_tables() -> dict[str, Any]:
    """Cross-check manuscript prose & tables against results_summary.json."""
    ms_path = REPO_ROOT / "manuscript" / "RFIE_v349a_manuscript.md"
    assert ms_path.is_file(), f"Missing manuscript: {ms_path}"
    ms_txt = ms_path.read_text(encoding="utf-8")

    missing_phrases = [p for p in _REQUIRED_PHRASES if p not in ms_txt]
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
    mismatches = [(k, val) for k, val in checks if val not in ms_txt]
    assert not mismatches, f"Manuscript number mismatches: {mismatches}"

    # Verify all 5 auto-generated tables exist and are non-empty.
    t_dir = REPO_ROOT / "manuscript" / "tables"
    tables = sorted(p.name for p in t_dir.glob("table*.md"))
    assert len(tables) == 5, f"Expected 5 tables, got {tables}"
    for t_name in tables:
        lines = (t_dir / t_name).read_text(encoding="utf-8").splitlines()
        assert len(lines) >= 6, f"Table {t_name} unexpectedly short ({len(lines)} lines)"

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript_checked": ms_path.relative_to(REPO_ROOT).as_posix(),
        "tables_verified": tables,
        "required_phrases_verified": len(_REQUIRED_PHRASES),
        "numeric_claims_verified": len(checks),
        "mismatches": mismatches,
        "phase6_pass": True,
    }


def main() -> int:
    rel = run_release_checks()
    ms = audit_manuscript_and_tables()
    out = {"release_checks": rel, "manuscript_audit": ms}
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    p_aud = AUDIT_DIR / "phase6_manuscript_and_release_audit.json"
    p_aud.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Phase 6 manuscript & release audit PASSED ({ms['numeric_claims_verified']} claims, {ms['required_phrases_verified']} phrases)")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
