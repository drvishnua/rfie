"""Level 2 Phase 4B CLI: real GPU blind EDIC-guarded adaptive MPC + IUT/Holm tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS, load_l2_cohort
from rfie.level2.l2_mpc_engine import build_l2_virtual_cohort, run_l2_mpc_simulation
from rfie.level2.l2_mpc_guards import (
    apply_anatomy_clustered_holm,
    compute_anatomy_clustered_inference,
)
from rfie.simulation.h4_decision_engine import (
    apply_holm_families,
    evaluate_site_h4_safety_and_efficacy,
)

_OUT_DIR = REPO_ROOT / "results" / "level2"
_ROOT = REPO_ROOT
_FREEZE_PATH = REPO_ROOT / "audits" / "level2" / "l2_results_freeze_manifest.json"
_REQUIRED_UPSTREAM = (
    "results/level2/l2_phase3_search_summary.json",
    "results/level2/l2_phase4a_calibration_summary.json",
    "results/level2/l2_stacked_posterior_draws.npz",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _verify_upstream_inputs(
    freeze_path: Path = _FREEZE_PATH,
    *,
    repo_root: Path = _ROOT,
    allow_missing_manifest: bool = False,
) -> dict[str, str]:
    """Fail-closed SHA-256 check of Phase 3/4A inputs against freeze manifest (F-10)."""
    if not freeze_path.is_file():
        if allow_missing_manifest:
            return {}
        raise RuntimeError(f"Missing required freeze manifest: {freeze_path}")
    raw_man = json.loads(freeze_path.read_text(encoding="utf-8"))
    files_map = raw_man.get("files") if isinstance(raw_man, dict) else None
    if not isinstance(files_map, dict) or not files_map:
        raise RuntimeError(f"Malformed freeze manifest 'files' dict: {freeze_path}")
    root_res = repo_root.resolve()
    verified: dict[str, str] = {}
    for rel in _REQUIRED_UPSTREAM:
        meta = files_map.get(rel)
        if not isinstance(meta, dict):
            raise RuntimeError(f"Missing required freeze manifest entry: {rel}")
        exp_sha, exp_bytes = meta.get("sha256"), meta.get("bytes")
        if not isinstance(exp_sha, str) or not _SHA256_RE.fullmatch(exp_sha):
            raise RuntimeError(f"Malformed sha256 metadata for {rel}: {exp_sha!r}")
        if not isinstance(exp_bytes, int) or isinstance(exp_bytes, bool) or exp_bytes <= 0:
            raise RuntimeError(f"Malformed bytes metadata for {rel}: {exp_bytes!r}")
        target = (root_res / rel).resolve()
        try:
            target.relative_to(root_res)
        except ValueError as exc:
            raise RuntimeError(f"Upstream path escapes repo root: {rel}") from exc
        if not target.is_file():
            raise RuntimeError(f"Missing frozen upstream input file on disk: {rel}")
        raw = target.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if len(raw) != exp_bytes or sha != exp_sha:
            raise RuntimeError(f"Upstream mismatch for {rel}: bytes={len(raw)}/{exp_bytes}, sha={sha}/{exp_sha}")  # noqa: E501
        verified[rel] = sha
    # Reject any path-traversal key anywhere inside the manifest 'files' mapping.
    for key in files_map:
        if not isinstance(key, str):
            raise RuntimeError(f"Non-string manifest key: {key!r}")
        cand = (root_res / key).resolve()
        try:
            cand.relative_to(root_res)
        except ValueError as exc:
            raise RuntimeError(f"Manifest entry escapes repo root: {key}") from exc
    return verified
_PROD_V: dict[str, int] = {
    "1A_HNSCC_Pure": 2619, "2A_NSCLC_Belderbos_RT": 3095, "3_PROSTATE": 2000,
    "4_GBM": 2000, "1B_HNSCC_Hybrid": 5000, "2B_NSCLC_Huang_CRT": 3571,
}
_SERIAL_OARS: dict[str, list[str]] = {
    "1A_HNSCC_Pure": ["spinal_cord", "brainstem"],
    "1B_HNSCC_Hybrid": ["spinal_cord", "brainstem"],
    "2A_NSCLC_Belderbos_RT": ["spinal_cord"],
    "2B_NSCLC_Huang_CRT": ["spinal_cord"],
    "3_PROSTATE": [],
    "4_GBM": ["brainstem", "optic_pathway"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-particles", type=int, default=2000)
    ap.add_argument("--vp-chunk-size", type=int, default=500)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    p3_p = _OUT_DIR / ("l2_phase3_smoke.json" if args.smoke else "l2_phase3_search_summary.json")
    if args.smoke and not p3_p.is_file():
        p3_p = _OUT_DIR / "l2_phase3_search_summary.json"
    p4a_npz = _OUT_DIR / ("l2_stacked_posterior_draws_smoke.npz" if args.smoke else "l2_stacked_posterior_draws.npz")  # noqa: E501
    if args.smoke and not p4a_npz.is_file():
        p4a_npz = _OUT_DIR / "l2_stacked_posterior_draws.npz"
    p3 = json.loads(p3_p.read_text(encoding="utf-8"))
    verified_inputs = _verify_upstream_inputs()
    npz_data = np.load(p4a_npz, allow_pickle=False)
    set_a_draws = np.asarray(npz_data["set_a"], dtype=np.float64)
    w_c = np.asarray(npz_data["stacking_weights_proto_c"], dtype=np.float64)
    m_names = [str(x) for x in npz_data["model_names"].tolist()]
    npz_sha = hashlib.sha256(p4a_npz.read_bytes()).hexdigest()

    n_p = 64 if args.smoke else args.n_particles
    sites_out: dict[str, Any] = {}
    site_evals: dict[str, dict[str, Any]] = {}
    for idx, cid in enumerate(ALL_L2_CONFIGS):
        coh = load_l2_cohort(cid, dev)
        v_n = 24 if args.smoke else _PROD_V[cid]
        roles = p3["configs"][cid]["candidate_roles"]
        ol_sched = roles.get("track_a_immune_sparing") or roles.get("track_a_oar_sparing") or roles["track_a_max_control"]  # noqa: E501
        vp = build_l2_virtual_cohort(coh, set_a_draws, v_patients=v_n, seed=8200 + idx)
        tel = run_l2_mpc_simulation(
            coh, vp, ol_sched, set_a_draws,
            n_particles=n_p, vp_chunk_size=args.vp_chunk_size, seed=9200 + idx, device=dev,
        )
        ev = evaluate_site_h4_safety_and_efficacy(
            vp, tel.sim, _SERIAL_OARS[cid], safety_only=(cid == "4_GBM")
        )
        site_evals[cid] = ev
        org_names = [sp.organ_id for sp in coh.oar_specs]
        ser_map = {
            oid: tel.sim.tox_mpc[:, org_names.index(oid)]
            for oid in _SERIAL_OARS[cid] if oid in org_names
        }
        anat_inf = compute_anatomy_clustered_inference(
            vp.case_idx, tel.sim.p_plus_std, tel.sim.p_plus_mpc,
            np.any(tel.sim.tox_std, axis=1), np.any(tel.sim.tox_mpc, axis=1),
            serial_mpc_by_organ=ser_map,
            n_boot=1000 if args.smoke else 10000, seed=9500 + idx,
        )
        ev_out = dict(ev)
        ev_out.update({
            "n_real_anatomies": coh.n_patients,
            "data_source": coh.data_source,
            "stats_scope_label": "SIMULATION_CONDITIONAL_VP_STATS_NOT_CLINICAL_POPULATION_PROOF",
            "c2_c4_test_method": "ONE_SIDED_EXACT_BINOMIAL_LOWER_TAIL_AT_P0_0.12_AND_0.015",
            "anatomy_clustered_inference": anat_inf,
            "edic_guard_reject_count": tel.edic_guard_reject_count,
            "no_safe_action_count": tel.no_safe_action_count,
            "total_decision_points": tel.total_decision_points,
            "no_safe_action_rate": round(tel.no_safe_action_rate, 6),
            "residual_guard_breach_count": tel.residual_guard_breach_count,
            "residual_guard_breach_rate": round(tel.residual_guard_breach_rate, 6),
            "edic_residual_breach_count": tel.edic_residual_breach_count,
            "edic_no_safe_halt_count": tel.edic_no_safe_halt_count,
            "no_sched_feas_halt_count": tel.no_sched_feas_halt_count,
            "no_safe_non_worsening_deesc_count": tel.no_safe_non_worsening_deesc_count,
            "n_all_fail_oar_cap": tel.n_all_fail_oar_cap,
            "n_all_fail_comp_guard": tel.n_all_fail_comp_guard,
            "n_all_fail_sched_feas": tel.n_all_fail_sched_feas,
            "n_all_fail_edic_guard": tel.n_all_fail_edic_guard,
            **tel.fallback_constraint_telemetry,
            "lookahead_top64_vs_2000_audit": tel.lookahead_truncation_audit,
            "adverse_oar_susceptibility_stress_audit": tel.adverse_oar_susceptibility_stress_audit,
            "oar_guard_susceptibility_mode": tel.adverse_oar_susceptibility_stress_audit["oar_guard_susceptibility_mode"],  # noqa: E501
            "edic_std_median_gy": tel.edic_std_median_gy,
            "edic_mpc_median_gy": tel.edic_mpc_median_gy,
            "pct_edic_std_gt_4gy": tel.pct_edic_std_gt_4gy,
            "pct_edic_mpc_gt_4gy": tel.pct_edic_mpc_gt_4gy,
            "d_blood_std_median_gy": tel.d_blood_std_median_gy,
            "d_blood_mpc_median_gy": tel.d_blood_mpc_median_gy,
            "temporal_action_distribution": tel.action_counts,
        })
        sites_out[cid] = ev_out
        print(f"[{cid}] N={coh.n_patients} V={v_n} tox={ev['hat_p_comp_std']:.3f}->{ev['hat_p_comp_mpc']:.3f} med_dP={ev['median_delta_p_plus_vs_std']:+.4f} edic_rej={tel.edic_guard_reject_count} no_safe={tel.no_safe_action_rate:.3f}", flush=True)  # noqa: E501

    vp_holm = apply_holm_families(
        site_evals,
        safety_sites=["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"],
        efficacy_sites=["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE"],
    )
    vp_holm["estimand_scope"] = "SIMULATION_CONDITIONAL_VP_OPERATING_CHARACTERISTICS"
    anat_holm = apply_anatomy_clustered_holm(
        sites_out,
        primary_sites=["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE"],
    )
    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
    out = {
        "smoke": bool(args.smoke),
        "params": {"v_patients_map": _PROD_V if not args.smoke else {c: 24 for c in ALL_L2_CONFIGS}, "n_particles": n_p, "vp_chunk_size": args.vp_chunk_size},  # noqa: E501
        "posterior_provenance": {
            "npz_path": str(p4a_npz.relative_to(REPO_ROOT)),
            "npz_sha256": npz_sha,
            "verified_upstream_input_hashes": verified_inputs,
            "model_names": m_names,
            "stacking_weights_proto_c": [round(float(x), 6) for x in w_c.tolist()],
        },
        "anatomy_clustered_holm": anat_holm,
        "simulation_conditional_vp_holm": vp_holm,
        "holm": vp_holm,
        "sites": sites_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2), "peak_vram_gb": round(peak_vram, 4),
    }
    out_p = _OUT_DIR / ("l2_phase4b_smoke.json" if args.smoke else "l2_phase4b_mpc_summary.json")
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"L2 Phase 4B done in {out['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
