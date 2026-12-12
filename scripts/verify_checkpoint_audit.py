"""Fast CPU-only independent verifier for the RFIE Mid-Project Checkpoint Audit package."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rfie.config import (  # noqa: E402
    AUDIT_DIR,
    FROZEN_MANIFEST_FILENAMES,
    MANIFEST_DIR,
    PREREG_LOCK_DIR,
    REPO_ROOT,
)

PREREG_OPENKBP_SHA256 = "fce4d181c1234d9737e09e04b3389cea074ad30dc2f86d6508326a05d800f793"
AMENDED_OPENKBP_SHA256 = "3571a1eba237605fab99284b320e23154d32978357c3c0eac9dede6fdc67a951"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _load_json(name: str) -> dict[str, Any]:
    path = AUDIT_DIR / name
    assert path.is_file(), f"Missing audit artifact: {name}"
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _check_manifests() -> dict[str, Any]:
    lock_dir = PREREG_LOCK_DIR / "manifests"
    hashes: dict[str, str] = {}
    for fname in FROZEN_MANIFEST_FILENAMES:
        p_act = MANIFEST_DIR / fname
        p_lck = lock_dir / fname
        assert p_act.is_file() and p_lck.is_file(), f"Missing manifest: {fname}"
        h_act = _sha256(p_act)
        if fname == "openkbp_release_manifest.json":
            h_lck = _sha256(p_lck)
            assert h_lck == PREREG_OPENKBP_SHA256, f"Unexpected locked OpenKBP hash: {h_lck}"
            assert h_act == AMENDED_OPENKBP_SHA256, f"Unexpected active OpenKBP hash: {h_act}"
            act_data = json.loads(p_act.read_text(encoding="utf-8"))
            assert act_data["preregistered_min_eligible_required"] == 100
            dev = act_data["post_registration_deviation"]
            assert dev["deviation_addendum_id"] == "OSF_Deviation_001"
            assert dev["effective_min_eligible_required"] == 78
        else:
            assert h_act == _sha256(p_lck), f"Manifest parity mismatch: {fname}"
        hashes[fname] = h_act
    return {
        "pass": True,
        "normalization": "canonical_lf (\\r\\n -> \\n)",
        "crlf_to_lf_reconciliation": (
            "site_tumor_provenance.csv and tumor_kinetics_priors.csv use CRLF on Windows "
            "and LF in git archive; canonical LF hashes match identically across platforms."
        ),
        "manifest_sha256": hashes,
    }


def _check_ast_and_line_limits() -> dict[str, Any]:
    src_pkg = REPO_ROOT / "src" / "rfie"
    for pyf in src_pkg.rglob("*.py"):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert "opt_frac" not in a.name.lower(), f"GPL ref {a.name} in {pyf.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "opt_frac" not in node.module.lower(), f"GPL ref {node.module} in {pyf.name}"

    counts: dict[str, int] = {}
    for sub in ("physics", "search", "ledger", "data"):
        for pyf in sorted((src_pkg / sub).glob("*.py")):
            n_lines = len(pyf.read_text(encoding="utf-8").splitlines())
            assert n_lines < 350, f"{pyf.name} has {n_lines} >= 350 lines"
            counts[f"src/rfie/{sub}/{pyf.name}"] = n_lines
    t1_script = REPO_ROOT / "scripts" / "run_phase3_step1_tier1.py"
    t1_lines = len(t1_script.read_text(encoding="utf-8").splitlines())
    assert t1_lines < 350, f"run_phase3_step1_tier1.py has {t1_lines} >= 350 lines"
    counts["scripts/run_phase3_step1_tier1.py"] = t1_lines
    return {"pass": True, "gpl_imports_found": 0, "module_line_counts": counts}


def _check_audits() -> dict[str, Any]:
    p0_env = _load_json("phase0_env_manifest.json")
    assert p0_env["pytorch"]["cuda_available"] is True
    assert p0_env["pytorch"]["rtx_4060_detected"] is True

    p0_vault = _load_json("phase0_schedule_vault_bench.json")
    assert p0_vault["total_rows"] == 250_000
    assert p0_vault["feasible_rows"] + p0_vault["rejected_rows"] == 250_000
    assert p0_vault["unique_schedule_ids"] == 250_000
    assert p0_vault["peak_rss_within_limit"] is True and p0_vault["peak_rss_mb"] < 400.0

    p0_g9 = _load_json("phase0_gate9_fu2026_audit.json")
    assert p0_g9["gate9_pass"] is True
    assert p0_g9["license_isolation"]["zero_gpl_imports_in_rfie"] is True
    assert abs(float(p0_g9["BED3_Gy"]) - 210.0) < 1e-6
    assert float(p0_g9["discrepancy_audit"]["max_survival_and_tcp_rel_err_pct"]) < 1.0

    p1_kbp = _load_json("openkbp_ingestion_audit.json")
    assert p1_kbp["gate10_pass"] is True
    assert p1_kbp["primary_sha256_continuity_verified"] is True
    assert p1_kbp["baseline_S_std_summary"]["n_cases"] == 78
    p5_sub = p1_kbp["phase5_3oar_sensitivity"]
    assert p5_sub["phase5_sha256_continuity_verified"] is True and p5_sub["n_eligible"] == 167

    p1_rb = _load_json("radiobio_registry_audit.json")
    assert p1_rb["overall_status"] == "COMPLETE"
    iv = p1_rb["domains"]["in_vitro"]
    assert (
        iv["exact_content_duplicates_removed"] + iv["unique_records"]
        == iv["total_validated_rows"]
    )
    assert iv["strict_photon_confirmed_unique_records"] == 3133
    assert iv["unresolved_modality_sensitivity_records"] == 159

    p1_bel = _load_json("belderbos2005_provenance_audit.json")
    assert p1_bel["status"] == "VERIFIED_FULL_TEXT_ZERO_EXCLUSIONS_N119"
    assert p1_bel["manifest_mutated"] is False
    br = p1_bel["manifest_frozen_row"]["expected_subgroup_breakdown"]
    assert br["rt_alone"] + br["sequential_crt"] == 119
    assert 119 + br["concurrent_crt_excluded_from_lkb"] == 156

    p2_g8 = _load_json("phase2_gate8_gpu_parity.json")
    assert p2_g8["gate8_pass"] is True and p2_g8["step2_verification"]["step2_pass"] is True
    assert p2_g8["warnings_count"] == 0 and float(p2_g8["peak_vram_gb"]) < 4.5

    p3_s1 = _load_json("phase3_step1_tier1_audit.json")
    assert p3_s1["step1_pass"] is True
    t1l = p3_s1["tier1_lattice"]
    assert t1l["unique_primary_le_8Gy"] + t1l["unique_exploratory_gt_8Gy"] == 282_320
    assert t1l["unique_combined_total"] == 282_320
    vs = p3_s1["tier1_evaluation"]["vault_summary"]
    assert vs["feasible_rows"] + vs["rejected_rows"] == vs["total_rows"] == 1_693_920
    # Non-pooling check across 2A and 2B Arm 0 OARs.
    arm0_cfg = p3_s1["arm0_baselines"]["configs"]
    oars_2a = set(arm0_cfg["2A_NSCLC_Belderbos_RT"]["strata"]["Moderate_Sparing"]["oar_ntcp"])
    oars_2b = set(arm0_cfg["2B_NSCLC_Huang_CRT"]["strata"]["Moderate_Sparing"]["oar_ntcp"])
    assert "esophagus_acute_rt_alone_belderbos2005" in oars_2a
    assert "esophagus_acute_crt_huang2012" not in oars_2a
    assert "esophagus_acute_crt_huang2012" in oars_2b
    assert "esophagus_acute_rt_alone_belderbos2005" not in oars_2b

    p3_1b = _load_json("phase3_step1b_remediation_audit.json")
    assert p3_1b["pareto_seeds_count"] == 57_855
    af = p3_1b["after_step1b"]
    assert af["1A_HNSCC_Pure"]["n_pareto_objectives"] == 6
    assert af["1B_HNSCC_Hybrid"]["n_pareto_objectives"] == 7
    assert af["1A_HNSCC_Pure"]["feasible_count_n31_matched"] == 78_274
    assert af["1B_HNSCC_Hybrid"]["feasible_count_n31_matched"] == 78_274
    for cid, cinfo in af.items():
        ch = cinfo["top_p_plus_champion"]
        assert ch["domain"] == "primary_le_8Gy" and float(ch["max_dose_gy"]) <= 8.0, cid
        tcp_est = math.exp(-(10.0 ** float(ch["log10_n_surv"])))
        assert abs(tcp_est - float(ch["tcp_eot"])) < 1e-5, f"TCP/N_surv mismatch for {cid}"
    for cid, cinfo in p3_s1["tier1_evaluation"]["configs"].items():
        ch = cinfo["top_p_plus_champion"]
        assert ch["domain"] == "primary_le_8Gy" and float(ch["max_dose_gy"]) <= 8.0, cid

    hm_path = REPO_ROOT / "results" / "phase3" / "tier1_handover_artifact_manifest.json"
    assert hm_path.is_file(), f"Missing {hm_path}"
    hm = json.loads(hm_path.read_text(encoding="utf-8"))
    rm_path = REPO_ROOT / "results" / "phase3" / "run_manifest_tier1.json"
    rm = json.loads(rm_path.read_text(encoding="utf-8"))
    assert hm["source_tree_clean"] is True
    assert hm["producing_git_sha"] == p3_s1["git_sha"] == p3_1b["git_sha"] == rm["git_sha"]
    for rel_src, exp_h in hm["source_files_sha256"].items():
        assert _sha256(REPO_ROOT / rel_src) == exp_h, f"Source hash mismatch: {rel_src}"

    p3_hnscc = _load_json("phase3_hnscc_apples_to_apples_addendum.json")
    assert p3_hnscc["pt_139_selection_audit"]["s_std_is_feasible_on_pt139"] is False
    assert p3_hnscc["baseline_feasible_median_case"]["n_s_std_feasible"] == 31
    n31_1a = p3_hnscc["apples_to_apples_strata"]["baseline_feasible_n31_subset"]["1A_HNSCC_Pure"]
    assert n31_1a["s_std_n31"]["feasible_count"] == 31

    ledger = _load_json("investigator_signoff_ledger.json")
    items = ledger["items"]
    bel_item = items["belderbos2005_nonconcurrent_n119"]
    assert bel_item["status"] == "APPROVED_AND_SIGNED" and bel_item["signed"] is True
    assert bel_item["audit_artifact_sha256"] == _sha256(
        AUDIT_DIR / "belderbos2005_provenance_audit.json"
    )
    osf_item = items["osf_deviation_001_openkbp_nmin"]
    assert osf_item["status"] == "TIMESTAMPED_ON_OSF" and osf_item["signed"] is True
    assert osf_item["osf_registration_url"] == "https://osf.io/b7nwa/overview"
    assert osf_item["addendum_sha256"] == _sha256(
        AUDIT_DIR / "OSF_Deviation_001_OpenKBP_Nmin.md"
    )
    assert osf_item["amended_manifest_sha256"] == AMENDED_OPENKBP_SHA256
    osf2_path = AUDIT_DIR / "OSF_Deviation_002_HNSCC_Matched_N31.md"
    assert osf2_path.is_file()
    osf2_item = items["osf_deviation_002_hnscc_matched_n31"]
    assert osf2_item["status"] == "TIMESTAMPED_ON_OSF" and osf2_item["signed"] is True
    assert osf2_item["addendum_sha256"] == _sha256(osf2_path)
    assert str(ledger["generated_utc"]) >= str(osf2_item["osf_snapshot_verified_utc"])
    t2_lock_path = REPO_ROOT / "results" / "phase3" / "tier2_init_lock.json"
    assert t2_lock_path.is_file()
    t2_lock = json.loads(t2_lock_path.read_text(encoding="utf-8"))
    assert t2_lock["seed_sha256"] == hm["pareto_seeds_artifact"]["sha256"]

    for rel_name in (
        "investigator_signoff_ledger.json",
        "phase3_hnscc_apples_to_apples_addendum.json",
    ):
        raw = (AUDIT_DIR / rel_name).read_text(encoding="utf-8")
        assert "C:\\Users" not in raw and "C:/Users" not in raw, f"Absolute path in {rel_name}"

    return {"pass": True, "pareto_seeds_count": 57_855, "vault_rows_verified": 1_693_920}


def main() -> int:
    """Run all checkpoint integrity checks on CPU and emit verification summary."""
    t0 = time.perf_counter()
    m_res = _check_manifests()
    ast_res = _check_ast_and_line_limits()
    aud_res = _check_audits()
    elapsed = round(time.perf_counter() - t0, 3)

    tracked_audits = sorted(
        f"audits/{p.name}"
        for p in AUDIT_DIR.iterdir()
        if p.is_file() and p.name != "checkpoint_audit_verification.json"
    )
    out_payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "checkpoint_scope": "Phases 0, 1, 2, and Phase 3 Step 1b",
        "manifests_check": m_res,
        "ast_and_line_limits_check": ast_res,
        "audits_arithmetic_and_isolation_check": aud_res,
        "verified_audit_files": {p: _sha256(REPO_ROOT / p) for p in tracked_audits},
        "all_checks_pass": bool(m_res["pass"] and ast_res["pass"] and aud_res["pass"]),
    }
    out_path = AUDIT_DIR / "checkpoint_audit_verification.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    assert "C:\\Users" not in out_path.read_text(encoding="utf-8")
    print(f"Checkpoint audit verification PASSED in {elapsed:.3f}s -> {out_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
