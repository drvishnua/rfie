"""Master programmatic results_summary.json assembler across Phases 1-5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from rfie.config import AUDIT_DIR, REPO_ROOT

_BINARY_EXTENSIONS = frozenset({".npz", ".parquet", ".png", ".zip", ".pt", ".npy"})
_TEXT_EXTENSIONS = frozenset({".json", ".csv", ".md", ".txt", ".yaml", ".yml", ".toml", ".py"})


def _lf_sha256(path: Path) -> str:
    raw = path.read_bytes()
    suf = path.suffix.lower()
    if suf not in _BINARY_EXTENSIONS and suf in _TEXT_EXTENSIONS:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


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

    p3 = loaded["phase3_tier2_audit"]
    l3_p = REPO_ROOT / "results" / "phase3" / "lens3_dynamic_isotcp_summary.csv"
    l3_counts: dict[str, int] = {}
    if l3_p.is_file():
        import csv
        for r in csv.DictReader(l3_p.open(encoding="utf-8")):
            reg = str(r.get("estimand_regime", "UNKNOWN"))
            l3_counts[reg] = l3_counts.get(reg, 0) + 1
    t2_summary = {
        c: {
            "nsga3": p3.get("nsga3", {}).get(c, {}),
            "map_elites": p3.get("map_elites", {}).get(c, {}),
            "convex_qp": p3.get("convex_benchmark", {}).get("configs", {}).get(c, {}),
        }
        for c in p3.get("nsga3", {})
    }
    bm = loaded["phase4a_stacking_cv"]["bayesian_models"]
    diag = bm["mcmc_diagnostics"]
    diag_a = diag.get("set_a", diag)
    n_calib = bm.get("n_calibration_points_direct_sf", bm.get("n_calibration_points"))
    p4b_sites = loaded["phase4b_h4_primary"]["sites"]
    p4b_holm = loaded["phase4b_h4_primary"]["holm"]
    gs_sites = global_sens.get("sites", {})
    lql_root = ntcp_lql.get("lql_high_dose_oar_audit", {})

    return {
        "protocol_version": "RFIE v3.4.9a",
        "source_artifacts_sha256": source_sha,
        "phase1_data_cohorts": {
            "openkbp_n_eligible_primary": loaded["openkbp_ingestion_audit"]["n_eligible"],
            "openkbp_n_total": loaded["openkbp_ingestion_audit"]["total_training_cases_inspected"],
            "in_vitro_records": n_calib,
            "direct_sf_count": n_calib,
        },
        "phase3_optimization": {
            "tier2_elapsed_sec": p3.get("elapsed_sec"),
            "hv_estimator": p3.get("hv_estimator"),
            "vault_summary": p3.get("vault_summary"),
            "convex_qp_status": p3.get("convex_benchmark", {}).get("benchmark_scope", "CONVERGED_CVX_QP"),  # noqa: E501
            "lens3_estimand_regime_counts": l3_counts,
            "tier2_configs_summary": t2_summary,
        },
        "phase4a_calibration_and_h1": {
            "direct_sf_count": n_calib,
            "mcmc_diagnostics": diag,
            "rank_split_rhat_max": diag_a.get("rank_split_rhat_max", diag_a.get("split_rhat_max")),
            "bulk_ess_min": diag_a.get("bulk_ess_min", diag_a.get("ess_min")),
            "tail_ess_min": diag_a.get("tail_ess_min"),
            "n_divergences": diag_a.get("n_divergences", 0),
            "e_bfmi_min": diag_a.get("e_bfmi_min"),
            "models": bm["models"],
            "h1a_estimand": next(
                (v.get("h1a_estimand") for v in loaded["phase4a_setB_h1"].values() if isinstance(v, dict) and "h1a_estimand" in v),  # noqa: E501
                "STRICT_NON_WORSENING_DELTA_P_PLUS_INDEP",
            ),
            "set_b_h1_verdicts": loaded["phase4a_setB_h1"],
        },
        "phase4b_h4_adaptive_mpc": {
            "primary_event_estimand": next(
                (v.get("primary_event_estimand") for v in p4b_sites.values() if isinstance(v, dict)),  # noqa: E501
                "SIMULATED_CLINICAL_TOXICITY_EVENT_CORRELATED_COPULA",
            ),
            "all_3_efficacy_family_passed": p4b_holm.get("all_3_efficacy_family_passed", p4b_holm.get("all_3_efficacy_confirmed")),  # noqa: E501
            "holm": p4b_holm,
            "sites": p4b_sites,
            "by_site_r3_summary": {
                c: {
                    "log10_p_wilcoxon": v.get("log10_p_wilcoxon_vs_std"),
                    "temporal_action_distribution": v.get("temporal_action_distribution"),
                    "fallback_rate": v.get("fallback_rate"),
                    "rho_event_sensitivity": v.get("rho_event_sensitivity"),
                }
                for c, v in p4b_sites.items()
            },
            "secondary_r50": loaded["phase4b_h4_r50"],
        },
        "phase5_sensitivity_and_viz": {
            "r4_summary": {
                "sobol_joint_tumour_plus_oar": {
                    c: v.get("sobol_joint_tumour_plus_oar") for c, v in gs_sites.items()
                },
                "pos_step_frac": {
                    c: v.get("morris_delta_p_plus", {}).get("pos_step_frac") for c, v in gs_sites.items()  # noqa: E501
                },
                "lql_scope_qualification": lql_root.get(
                    "scope_qualification", "LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL"
                ),
            },
            "global_sensitivity": global_sens,
            "ntcp_and_lql_audits": ntcp_lql,
            "geometry_sensitivity": geom_sens,
            "figures": figure_files,
        },
    }
