"""Phase 4A Runner: Protocol A/C Calibration, Stacking, Set A/B H1b/H1a, & 6 Op Points."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch

from rfie.calibration.bayesian_models import (
    check_convergence_gates,
    fit_and_stack_survival_models,
    sample_site_posterior_draws,
)
from rfie.calibration.calibration_data import (
    load_in_vitro_calibration_records,
    protocol_a_chronological_splits,
    protocol_c_grouped_folds,
    split_direct_vs_derived_records,
)
from rfie.calibration.h1_decisions_and_op_points import (
    evaluate_6_operating_points_config,
    evaluate_set_b_h1_decisions,
    lock_set_a_candidates,
)
from rfie.calibration.posterior_eval_cuda import load_locked_candidate_pools
from rfie.config import AUDIT_DIR, REPO_ROOT
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort, load_openkbp_hnscc_cohort
from rfie.stats.level1_ntcp_overlay import evaluate_level1_ntcp_overlay

_ALL_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_STRATA_2B: tuple[str, ...] = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")


def _git_out(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "UNKNOWN"


def _source_tree_clean() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "src/", "manifests/", "scripts/"],
            cwd=str(REPO_ROOT), text=True,
        ).strip()
        return out == ""
    except Exception:
        return False


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _source_files_sha256() -> dict[str, str]:
    files: list[Path] = []
    for sub in ("physics", "calibration"):
        files.extend(sorted((REPO_ROOT / "src" / "rfie" / sub).rglob("*.py")))
    files.append(REPO_ROOT / "scripts" / "run_phase4a_calibration_and_h1.py")
    return {p.relative_to(REPO_ROOT).as_posix(): _lf_sha256(p) for p in sorted(set(files))}


def run_phase4a(*, smoke: bool = False) -> int:
    """Execute Phase 4A end-to-end (production or --smoke)."""
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        _ = torch.zeros(1, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = float(proc.memory_info().rss) / (1024.0**2)

    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    n_draws = 32 if smoke else 2400
    n_draws_b_max = 64 if smoke else 3000
    print(f"[Phase4A] Starting ({'SMOKE' if smoke else 'PROD'}) on {dev_name} | draws={n_draws}", flush=True)  # noqa: E501

    cohort: OpenKbpHnsccCohort | None = None
    kbp_path = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
    if kbp_path.is_file():
        cohort = load_openkbp_hnscc_cohort(kbp_path, device=dev)

    lock, recs_all = load_in_vitro_calibration_records()
    direct_recs, derived_recs = split_direct_vs_derived_records(recs_all)
    recs = direct_recs
    pool_stats: dict[str, dict[str, int]] = {}
    _, pools, exp_counts = load_locked_candidate_pools(
        cohort=cohort, device=dev, pool_stats_out=pool_stats
    )
    if smoke:
        recs = recs[:240]
        pools = {k: v[:12] for k, v in pools.items()}

    t_a = time.perf_counter()
    proto_a_splits, proto_a_meta = protocol_a_chronological_splits(recs)
    proto_c_folds, proto_c_meta = protocol_c_grouped_folds(recs)
    bayes_res = fit_and_stack_survival_models(
        recs, proto_a_splits, proto_c_folds,
        set_a_seed=int(lock["mcmc"]["set_a_seed"]),
        set_b_seed=int(lock["mcmc"]["set_b_seed"]),
        n_draws=n_draws, n_draws_b_max=n_draws_b_max,
    )
    bayes_res["n_total_strict_photon_records"] = len(recs_all)
    bayes_res["n_derived_ab_records"] = len(derived_recs)
    t_bayes = time.perf_counter() - t_a
    print(
        f"[Phase4A] Calibration+Stacking={t_bayes:.2f}s | "
        f"Rhat={bayes_res['mcmc_diagnostics']['set_a']['split_rhat_max']} | "
        f"ESS={bayes_res['mcmc_diagnostics']['set_a']['ess_min']}",
        flush=True,
    )
    lq_a = bayes_res.pop("lq_draws_set_a")
    lq_b = bayes_res.pop("lq_draws_set_b")
    st_idx_b = bayes_res.pop("stacked_model_index_set_b")
    st_w_vec = bayes_res.pop("stacking_weights_vec")
    st_m_names = bayes_res.pop("model_names")

    site_draws_a = {
        s: sample_site_posterior_draws(s, lq_a, seed=4201 + i, n_draws=n_draws)
        for i, s in enumerate(("HNSCC", "NSCLC", "PROSTATE", "GBM"))
    }
    site_draws_b = {
        s: sample_site_posterior_draws(s, lq_b, seed=4202 + i, n_draws=n_draws_b_max)
        for i, s in enumerate(("HNSCC", "NSCLC", "PROSTATE", "GBM"))
    }

    locked_summary: dict[str, Any] = {}
    set_b_results: dict[str, Any] = {}
    op_point_rows: list[dict[str, Any]] = []
    level1_rows: list[dict[str, Any]] = []
    n_outer = 32 if smoke else 1000

    for cid in _ALL_CONFIGS:
        site_id = CONFIG_SITE_MAP[cid]
        strata = _STRATA_2B if cid == "2B_NSCLC_Huang_CRT" else ("Moderate_Sparing",)
        for st in strata:
            key = f"{cid}__{st}" if cid == "2B_NSCLC_Huang_CRT" else cid
            print(f"[Phase4A] Set A lock -> Set B eval: {key}", flush=True)
            l_a = lock_set_a_candidates(
                cid, pools[cid], site_draws_a[site_id],
                cohort=cohort if "HNSCC" in cid else None, stratum=st, device=dev,
            )
            r_b = evaluate_set_b_h1_decisions(
                l_a, site_draws_b[site_id],
                cohort=cohort if "HNSCC" in cid else None,
                initial_draws=n_draws, device=dev,
            )
            locked_summary[key] = {
                "config_id": cid, "stratum": st, "status": l_a["status"],
                "h1b_champion_id": l_a["h1b_champion"].schedule_id if l_a["h1b_champion"] else None,
                "champion_schedule": l_a.get("champion_schedule"),
                "h1a_candidate_ids": [c.schedule_id for c in l_a["h1a_candidates"]],
                "e_setA_tcp_std": l_a.get("e_setA_tcp_std"),
                "e_setA_pplus_std": l_a.get("e_setA_pplus_std"),
                "e_setA_pplus_champ": l_a.get("e_setA_pplus_champ"),
            }
            set_b_results[key] = r_b
            if st == "Moderate_Sparing" and l_a["h1b_champion"] is not None:
                op_point_rows.extend(evaluate_6_operating_points_config(
                    cid, l_a["h1b_champion"], site_draws_b[site_id], device=dev
                ))
            if l_a["h1b_champion"] is not None:
                e_tcp_std = float(l_a["e_setA_tcp_std"])
                e_tcp_ch = e_tcp_std + float(r_b.get("e_setB_delta_tcp", 0.0))
                level1_rows.append({
                    "role": "h1b_champion",
                    **evaluate_level1_ntcp_overlay(
                        cid, l_a["s_std"], l_a["h1b_champion"], e_tcp_std, e_tcp_ch,
                        cohort=cohort if "HNSCC" in cid else None,
                        stratum=st, n_outer=n_outer, device=dev,
                    ),
                })
                if len(l_a["h1a_candidates"]) > 1:
                    best_h1a = l_a["h1a_candidates"][1]
                    level1_rows.append({
                        "role": "best_h1a_candidate",
                        **evaluate_level1_ntcp_overlay(
                            cid, l_a["s_std"], best_h1a, e_tcp_std, e_tcp_ch,
                            cohort=cohort if "HNSCC" in cid else None,
                            stratum=st, n_outer=n_outer, device=dev,
                        ),
                    })
        peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    )
    elapsed = round(time.perf_counter() - t0, 3)

    tmp_ctx = tempfile.TemporaryDirectory() if smoke else None
    out_root = Path(tmp_ctx.name) if tmp_ctx is not None else REPO_ROOT
    p4_dir = out_root / "results" / "phase4"
    p4_dir.mkdir(parents=True, exist_ok=True)

    stack_obj = {
        "protocol_a": proto_a_meta, "protocol_c": proto_c_meta,
        "bayesian_models": bayes_res, "exploratory_gt_8gy_counts": exp_counts,
        "candidate_pool_stats": pool_stats,
    }
    p_stack = p4_dir / "phase4a_stacking_and_cv_summary.json"
    p_lock_a = p4_dir / "phase4a_locked_setA_candidates.json"
    p_set_b = p4_dir / "phase4a_h1b_h1a_setB_results.json"
    p_op = p4_dir / "phase4a_operating_point_sensitivity.csv"
    p_lvl1 = p4_dir / "phase4a_level1_ntcp_sensitivity.json"
    p_post_npz = p4_dir / "phase4a_stacked_posterior_draws.npz"
    import numpy as np
    np.savez_compressed(
        p_post_npz,
        draws_set_b=lq_b, alpha=lq_b[:, 0], beta=lq_b[:, 1],
        log_sigma_obs=lq_b[:, 3], log_tau_exp=lq_b[:, 4],
        model_index=st_idx_b, model_names=np.asarray(st_m_names),
        stacking_weights=np.asarray(st_w_vec, dtype=np.float64),
    )
    p_stack.write_text(json.dumps(stack_obj, indent=2) + "\n", encoding="utf-8")
    p_lock_a.write_text(json.dumps(locked_summary, indent=2) + "\n", encoding="utf-8")
    p_set_b.write_text(json.dumps(set_b_results, indent=2) + "\n", encoding="utf-8")
    p_lvl1.write_text(json.dumps({
        "ntcp_framework_label": "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR",
        "results": level1_rows,
    }, indent=2) + "\n", encoding="utf-8")
    if op_point_rows:
        with p_op.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(op_point_rows[0].keys()))
            w.writeheader()
            w.writerows(op_point_rows)

    if not smoke:
        git_sha, git_tree, src_clean = _git_out("rev-parse", "HEAD"), _git_out("rev-parse", "HEAD^{tree}"), _source_tree_clean()  # noqa: E501
        gates_ok = check_convergence_gates(bayes_res["mcmc_diagnostics"], set_b_results)
        audit_obj = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": git_sha, "git_tree_sha": git_tree, "source_tree_clean": src_clean,
            "consumed_phase1_sha256": lock["phase1_inputs"]["in_vitro_registry_parquet"]["sha256"],
            "consumed_tier1_sha256": lock["phase3_inputs"]["tier1_pareto_seeds_parquet"]["sha256"],
            "consumed_tier2_sha256": lock["phase3_inputs"]["tier2_nsga3_pareto_fronts_parquet"]["sha256"],  # noqa: E501
            "device": dev_name, "elapsed_sec": elapsed,
            "peak_vram_gb": round(peak_vram_gb, 6), "peak_rss_mb": round(peak_rss_mb, 2),
            "mcmc_gates_passed": gates_ok,
            "stacking_summary": stack_obj, "set_b_results": set_b_results,
            "phase4a_pass": (peak_vram_gb < 4.5 and len(set_b_results) >= 6 and gates_ok),
        }
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        p_aud = AUDIT_DIR / "phase4a_calibration_h1_audit.json"
        p_aud.write_text(json.dumps(audit_obj, indent=2) + "\n", encoding="utf-8")
        man_obj = {
            "generated_utc": audit_obj["generated_utc"],
            "producing_git_sha": git_sha, "producing_git_tree_sha": git_tree,
            "source_tree_clean": src_clean, "source_files_sha256": _source_files_sha256(),
            "artifacts": {
                "phase4a_calibration_h1_audit_json": _lf_sha256(p_aud),
                "phase4a_stacking_and_cv_summary_json": _lf_sha256(p_stack),
                "phase4a_locked_setA_candidates_json": _lf_sha256(p_lock_a),
                "phase4a_h1b_h1a_setB_results_json": _lf_sha256(p_set_b),
                "phase4a_level1_ntcp_sensitivity_json": _lf_sha256(p_lvl1),
                "phase4a_operating_point_sensitivity_csv": _lf_sha256(p_op),
                "phase4a_stacked_posterior_draws_npz": _lf_sha256(p_post_npz),
            },
        }
        (p4_dir / "phase4a_handover_artifact_manifest.json").write_text(
            json.dumps(man_obj, indent=2) + "\n", encoding="utf-8"
        )
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    print(
        f"Phase 4A ({'SMOKE' if smoke else 'PROD'}) complete in {elapsed:.2f}s | "
        f"configs={len(set_b_results)} | op_rows={len(op_point_rows)} | VRAM={peak_vram_gb:.4f} GB",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RFIE Phase 4A calibration & H1 runner.")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test in temp dir.")
    args = parser.parse_args()
    return run_phase4a(smoke=bool(args.smoke))


if __name__ == "__main__":
    raise SystemExit(main())
