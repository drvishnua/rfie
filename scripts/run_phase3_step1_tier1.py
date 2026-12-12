"""Phase 3 Step 1 Runner: Arm 0 Baselines, Lens 2 H2b Surface, and Tier 1 Exhaustive Lattice."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch

from rfie.config import AUDIT_DIR, REPO_ROOT
from rfie.search.arm0_and_lens2 import (
    load_openkbp_hnscc_cohort,
    run_arm0_baselines,
    run_lens2_h2b_surface,
)
from rfie.search.tier1_evaluator import evaluate_tier1_to_vault
from rfie.search.tier1_lattice import (
    FROZEN_TIER1_CANONICAL_SHA256,
    generate_tier1_schedule_tensors,
)


def _git_out(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        return "UNKNOWN"


def _source_tree_clean() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "src/", "manifests/", "scripts/"],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
        return out == ""
    except Exception:
        return False


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _source_files_sha256() -> dict[str, str]:
    files: list[Path] = []
    for sub in ("physics", "search", "ledger"):
        files.extend(sorted((REPO_ROOT / "src" / "rfie" / sub).rglob("*.py")))
    files.append(REPO_ROOT / "scripts" / "run_phase3_step1_tier1.py")
    return {p.relative_to(REPO_ROOT).as_posix(): _lf_sha256(p) for p in sorted(set(files))}


def main() -> int:
    """Execute Phase 3 Step 1 end-to-end and emit audit + run manifest JSONs."""
    t_all = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    t1_set = generate_tier1_schedule_tensors()
    dt_gen = time.perf_counter() - t0
    assert t1_set.canonical_set_sha256 == FROZEN_TIER1_CANONICAL_SHA256
    assert int(t1_set.d_padded.shape[0]) == 282_320
    assert int(t1_set.is_primary.sum()) == 213_483
    assert int((~t1_set.is_primary).sum()) == 68_837

    cohort = load_openkbp_hnscc_cohort(device=dev)

    t1 = time.perf_counter()
    arm0_res = run_arm0_baselines(cohort, device=dev)
    dt_arm0 = time.perf_counter() - t1

    t2 = time.perf_counter()
    lens2_res = run_lens2_h2b_surface()
    dt_lens2 = time.perf_counter() - t2

    v_dir = REPO_ROOT / "data" / "vault" / "phase3_tier1"
    if v_dir.exists():
        shutil.rmtree(v_dir)
    eval_res = evaluate_tier1_to_vault(t1_set, cohort, vault_dir=v_dir, device=dev)
    total_sec = time.perf_counter() - t_all

    # Champion vs S_std comparison per config (matched N=31 for 1A/1B, Moderate_Sparing for Tier B).
    champ_vs_std: dict[str, Any] = {}
    for cid, cinfo in eval_res["configs"].items():
        champ = cinfo["top_p_plus_champion"]
        if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
            n31_s = arm0_res["configs"][cid]["s_std_n31_feasible_subset"]
            n47_s = arm0_res["configs"][cid]["s_std_n47_infeasible_subset"]
            std_p, std_t = n31_s["s_std_p_plus_mean"], n31_s["s_std_tcp_mean"]
            extra_cmp = {
                "basis": "matched_N31_s_std_feasible_subset",
                "s_std_n47_p_plus_mean": n47_s["s_std_p_plus_mean"],
                "tier1_champion_n47_p_plus_mean": (
                    champ["p_plus_indep_n47_mean"] if champ else None
                ),
            }
        else:
            mod_s = arm0_res["configs"][cid]["strata"]["Moderate_Sparing"]
            std_p, std_t = mod_s["s_std_p_plus"], mod_s["s_std_tcp"]
            extra_cmp = {"basis": "tier_b_moderate_sparing"}
        champ_vs_std[cid] = {
            **extra_cmp,
            "s_std_tcp_eot": std_t,
            "s_std_p_plus_indep": std_p,
            "tier1_champion_tcp_eot": champ["tcp_eot"] if champ else None,
            "tier1_champion_p_plus_indep": champ["p_plus_indep"] if champ else None,
            "delta_p_plus_indep": (
                round(champ["p_plus_indep"] - std_p, 6) if champ else None
            ),
        }

    git_sha = _git_out("rev-parse", "HEAD")
    git_tree_sha = _git_out("rev-parse", "HEAD^{tree}")
    src_clean = _source_tree_clean()
    src_hashes = _source_files_sha256()

    audit_payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_tree_sha": git_tree_sha,
        "source_tree_clean": src_clean,
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "tier1_lattice": {
            "raw_counts_by_family": t1_set.raw_counts,
            "raw_total": sum(t1_set.raw_counts.values()),
            "unique_counts_by_family": t1_set.unique_counts,
            "duplicates_removed_by_family": t1_set.dup_counts,
            "unique_combined_total": int(t1_set.d_padded.shape[0]),
            "unique_primary_le_8Gy": int(t1_set.is_primary.sum()),
            "unique_exploratory_gt_8Gy": int((~t1_set.is_primary).sum()),
            "canonical_set_sha256": t1_set.canonical_set_sha256,
        },
        "arm0_baselines": arm0_res,
        "lens2_h2b": lens2_res,
        "tier1_evaluation": {
            "elapsed_sec": eval_res["elapsed_sec"],
            "peak_vram_gb": eval_res["peak_vram_gb"],
            "peak_rss_mb": eval_res["peak_rss_mb"],
            "vault_summary": eval_res["vault_summary"],
            "configs": eval_res["configs"],
            "champion_vs_s_std": champ_vs_std,
        },
        "step1_pass": (
            eval_res["vault_summary"]["total_rows"] == 282_320 * 6
            and eval_res["peak_vram_gb"] < 4.5
            and lens2_res["surface_rows"] == 108
        ),
    }
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = AUDIT_DIR / "phase3_step1_tier1_audit.json"
    rem_path = AUDIT_DIR / "phase3_step1b_remediation_audit.json"
    before_step1: dict[str, Any] = {}
    if rem_path.exists():
        before_step1 = json.loads(rem_path.read_text(encoding="utf-8")).get("before_step1", {})
    elif audit_path.exists():
        prev_cfg = json.loads(audit_path.read_text(encoding="utf-8")).get(
            "tier1_evaluation", {}
        ).get("configs", {})
        before_step1 = {
            cid: {
                "feasible_total": v.get("feasible_total"),
                "pareto_front_primary_count": v.get("pareto_front_primary_count"),
                "pareto_front_exploratory_count": v.get("pareto_front_exploratory_count"),
                "top_p_plus_champion": v.get("top_p_plus_champion"),
            }
            for cid, v in prev_cfg.items()
        }
    audit_path.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

    rem_payload: dict[str, Any] = {
        "generated_utc": audit_payload["generated_utc"],
        "git_sha": audit_payload["git_sha"],
        "pareto_seeds_path": eval_res["pareto_seeds_path"],
        "pareto_seeds_count": eval_res["pareto_seeds_count"],
        "before_step1": before_step1,
        "after_step1b": {
            cid: {
                "n_pareto_objectives": v.get("n_pareto_objectives"),
                "feasible_total": v.get("feasible_total"),
                "feasible_count_n31_matched": v.get("feasible_count_n31_matched"),
                "feasible_count_pt139": v.get("feasible_count_pt139"),
                "feasible_count_all78": v.get("feasible_count_all78"),
                "feasible_count_cohort_mean": v.get("feasible_count_cohort_mean"),
                "pareto_front_primary_count": v.get("pareto_front_primary_count"),
                "pareto_front_exploratory_count": v.get("pareto_front_exploratory_count"),
                "top_p_plus_champion": v.get("top_p_plus_champion"),
                "top_exploratory_champion": v.get("top_exploratory_champion"),
            }
            for cid, v in eval_res["configs"].items()
        },
    }
    rem_payload["git_tree_sha"] = git_tree_sha
    rem_payload["source_tree_clean"] = src_clean
    rem_path.write_text(json.dumps(rem_payload, indent=2) + "\n", encoding="utf-8")

    manifest_payload: dict[str, Any] = {
        "generated_utc": audit_payload["generated_utc"],
        "git_sha": audit_payload["git_sha"],
        "git_tree_sha": git_tree_sha,
        "source_tree_clean": src_clean,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_device": audit_payload["device"],
        "seed": "deterministic_enumeration",
        "timings_sec": {
            "tier1_generation": round(dt_gen, 3),
            "arm0_baselines": round(dt_arm0, 3),
            "lens2_h2b_surface": round(dt_lens2, 3),
            "tier1_gpu_eval_and_vault": eval_res["elapsed_sec"],
            "total_wall_sec": round(total_sec, 3),
        },
        "peak_vram_gb": eval_res["peak_vram_gb"],
        "peak_rss_mb": eval_res["peak_rss_mb"],
        "vault_dir": eval_res["vault_dir"],
        "vault_total_rows": eval_res["vault_summary"]["total_rows"],
        "pareto_seeds_path": eval_res["pareto_seeds_path"],
        "pareto_seeds_count": eval_res["pareto_seeds_count"],
        "audit_path": "audits/phase3_step1_tier1_audit.json",
    }
    p3_dir = REPO_ROOT / "results" / "phase3"
    p3_dir.mkdir(parents=True, exist_ok=True)
    (p3_dir / "run_manifest_tier1.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )

    seeds_path = REPO_ROOT / eval_res["pareto_seeds_path"]
    seeds_tbl = pq.read_table(seeds_path)
    counts_cfg: dict[str, dict[str, int]] = {}
    for cfg_v, dom_v in zip(
        seeds_tbl.column("site_config").to_pylist(),
        seeds_tbl.column("domain").to_pylist(),
        strict=True,
    ):
        d_c = counts_cfg.setdefault(str(cfg_v), {"primary_le_8Gy": 0, "exploratory_gt_8Gy": 0})
        d_c[str(dom_v)] = d_c.get(str(dom_v), 0) + 1
    v_cm = eval_res["vault_committed_manifest"]
    vs_sum = eval_res["vault_summary"]
    handover_manifest = {
        "generated_utc": audit_payload["generated_utc"],
        "producing_git_sha": git_sha,
        "producing_git_tree_sha": git_tree_sha,
        "source_tree_clean": src_clean,
        "source_files_sha256": src_hashes,
        "run_id": eval_res["vault_run_id"],
        "pareto_seeds_artifact": {
            "relpath": eval_res["pareto_seeds_path"],
            "sha256": hashlib.sha256(seeds_path.read_bytes()).hexdigest(),
            "size_bytes": seeds_path.stat().st_size,
            "row_count": int(seeds_tbl.num_rows),
            "schema": [{"name": f.name, "type": str(f.type)} for f in seeds_tbl.schema],
            "counts_by_config_and_domain": counts_cfg,
        },
        "schedule_vault_artifact": {
            "vault_relpath": eval_res["vault_dir"],
            "total_rows": vs_sum["total_rows"],
            "feasible_rows": vs_sum["feasible_rows"],
            "rejected_rows": vs_sum["rejected_rows"],
            "unique_schedule_ids": vs_sum["unique_schedule_ids"],
            "committed_chunk_count": v_cm["committed_chunk_count"],
            "vault_merkle_sha256": v_cm["vault_merkle_sha256"],
            "committed_chunks": v_cm["committed_chunks"],
        },
        "tier2_consumption_contract": (
            "Phase 3 Step 2 (NSGA-III / MAP-Elites) MUST assert sha256("
            "results/phase3/tier1_pareto_seeds.parquet) == pareto_seeds_artifact.sha256 "
            "before launching."
        ),
    }
    (p3_dir / "tier1_handover_artifact_manifest.json").write_text(
        json.dumps(handover_manifest, indent=2) + "\n", encoding="utf-8"
    )
    rows_n = eval_res["vault_summary"]["total_rows"]
    print(
        f"Phase 3 Step 1 complete in {total_sec:.2f}s | rows={rows_n} "
        f"| VRAM={eval_res['peak_vram_gb']:.4f} GB | RSS={eval_res['peak_rss_mb']:.1f} MB"
    )
    return 0 if audit_payload["step1_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
