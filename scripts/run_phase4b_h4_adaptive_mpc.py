"""Phase 4B Runner: H4 Noisy Adaptive MPC, Blinded Pilot, IUT/Holm, & R=50 Sensitivity."""

from __future__ import annotations

import argparse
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
import pyarrow.parquet as pq
import torch

from rfie.config import AUDIT_DIR, REPO_ROOT
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort, load_openkbp_hnscc_cohort
from rfie.search.tier2_init import ScheduleGenome, genome_from_lists, standard_clinical_genome
from rfie.simulation.h4_decision_engine import (
    apply_holm_families,
    evaluate_site_h4_safety_and_efficacy,
    run_secondary_outer_r50,
    size_from_blinded_pilot,
)
from rfie.simulation.mpc_particle_controller import run_mpc_simulation
from rfie.simulation.mpc_virtual_patients import (
    generate_paired_virtual_cohort,
    get_phase4b_posterior_draws,
    load_and_verify_phase4b_lock,
)

_ALL_6: tuple[str, ...] = (
    "1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE",
    "4_GBM", "1B_HNSCC_Hybrid", "2B_NSCLC_Huang_CRT",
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
            cwd=str(REPO_ROOT), text=True,
        ).strip()
        return out == ""
    except Exception:
        return False


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _source_files_sha256() -> dict[str, str]:
    files: list[Path] = []
    for sub in ("physics", "calibration", "simulation", "stats"):
        files.extend(sorted((REPO_ROOT / "src" / "rfie" / sub).rglob("*.py")))
    files.append(REPO_ROOT / "scripts" / "run_phase4b_h4_adaptive_mpc.py")
    return {p.relative_to(REPO_ROOT).as_posix(): _lf_sha256(p) for p in sorted(set(files))}


def _load_locked_ol_genomes(locked_path: Path) -> dict[str, ScheduleGenome]:
    """Load locked Phase 4A open-loop anchor (best_h1a if present, else h1b_champion)."""
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    target_ids: dict[str, str] = {}
    for cid in _ALL_6:
        k = "2B_NSCLC_Huang_CRT__Moderate_Sparing" if cid == "2B_NSCLC_Huang_CRT" else cid
        cands = locked[k]["h1a_candidate_ids"]
        target_ids[cid] = str(cands[1] if len(cands) > 1 else locked[k]["h1b_champion_id"])

    need = set(target_ids.values())
    by_sid: dict[str, ScheduleGenome] = {}
    for rel in (
        "results/phase3/tier1_pareto_seeds.parquet",
        "results/phase3/tier2_nsga3_pareto_fronts.parquet",
    ):
        tbl = pq.read_table(REPO_ROOT / rel, columns=["schedule_id", "payload_json"])
        sids = tbl.column("schedule_id").to_pylist()
        pls = tbl.column("payload_json").to_pylist()
        for sid, pl_s in zip(sids, pls, strict=True):
            if sid in need and sid not in by_sid:
                pl = json.loads(str(pl_s))
                by_sid[sid] = genome_from_lists(pl["d"], pl["t"], pl["dr"])
    return {cid: by_sid[sid] for cid, sid in target_ids.items()}


def run_phase4b(*, smoke: bool = False) -> int:
    """Execute Phase 4B H4 Adaptive MPC end-to-end (production or --smoke)."""
    t0 = time.perf_counter()
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        _ = torch.zeros(1, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = float(proc.memory_info().rss) / (1024.0**2)
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"

    lock = load_and_verify_phase4b_lock(smoke=smoke)
    ss = lock["safety_and_sample_size"]
    mc = lock["mpc_controller"]
    v_pilot = 24 if smoke else int(ss["pilot_v"])
    n_part = 32 if smoke else int(mc["n_particles"])
    r_outer = 4 if smoke else int(ss["secondary_outer_r"])
    print(f"[Phase4B] Starting ({'SMOKE' if smoke else 'PROD'}) on {dev_name} | N_p={n_part}", flush=True)  # noqa: E501

    post_meta: dict[str, Any] = {}
    post_draws = get_phase4b_posterior_draws(
        n_draws=64 if smoke else 1000, lock=lock, smoke=smoke, meta_out=post_meta
    )
    ol_genomes = _load_locked_ol_genomes(REPO_ROOT / "results" / "phase4" / "phase4a_locked_setA_candidates.json")  # noqa: E501

    cohort: OpenKbpHnsccCohort | None = None
    kbp_path = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
    if kbp_path.is_file():
        cohort = load_openkbp_hnscc_cohort(kbp_path, device=dev)

    pilot_sizing: dict[str, Any] = {}
    site_results: dict[str, Any] = {}
    outer_r50_res: dict[str, Any] = {}

    for idx_c, cid in enumerate(_ALL_6):
        ts = time.perf_counter()
        cfg_meta = lock["cohorts"][cid]
        serial_oars = list(cfg_meta["serial_cns_oars"])
        g_std = standard_clinical_genome(cid)
        g_ol = ol_genomes[cid]

        # 1. Blinded Pilot (strictly discarded).
        vp_p = generate_paired_virtual_cohort(
            cid, v_pilot, post_draws, seed=int(ss["pilot_seed"]) + idx_c * 10,
            sigma_obs=float(mc["sigma_obs"]), cohort=cohort if "HNSCC" in cid else None,
        )
        sim_p = run_mpc_simulation(
            vp_p, g_std, g_ol, post_draws, cohort=cohort if "HNSCC" in cid else None,
            n_particles=n_part, sigma_obs=float(mc["sigma_obs"]),
            seed=int(ss["pilot_seed"]) + idx_c * 10 + 5, device=dev,
        )
        p_info = size_from_blinded_pilot(
            vp_p, sim_p, serial_oars, v_min=64 if smoke else int(ss["confirmatory_v_min"]),
            v_max=64 if smoke else int(ss["confirmatory_v_max"]),
        )
        pilot_sizing[cid] = p_info
        v_conf = 64 if smoke else int(p_info["v_confirmatory_locked"])

        # 2. Primary Confirmatory MLE + Level 2 Run.
        vp_c = generate_paired_virtual_cohort(
            cid, v_conf, post_draws, seed=int(ss["confirmatory_seed_base"]) + idx_c * 100,
            sigma_obs=float(mc["sigma_obs"]), cohort=cohort if "HNSCC" in cid else None,
        )
        sim_c = run_mpc_simulation(
            vp_c, g_std, g_ol, post_draws, cohort=cohort if "HNSCC" in cid else None,
            n_particles=n_part, sigma_obs=float(mc["sigma_obs"]),
            seed=int(ss["confirmatory_seed_base"]) + idx_c * 100 + 50, device=dev,
        )
        res_c = evaluate_site_h4_safety_and_efficacy(
            vp_c, sim_c, serial_oars, safety_only=bool(cfg_meta.get("safety_only", False))
        )
        if cfg_meta.get("model_conditional_cross_cohort_extrapolation"):
            res_c["model_conditional_cross_cohort_extrapolation"] = True
        site_results[cid] = res_c

        # 3. Secondary Outer Level 1 R=50 Sensitivity (cannot alter primary decisions).
        outer_r50_res[cid] = run_secondary_outer_r50(
            vp_c, sim_c, g_std, g_ol, serial_oars,
            r_outer=r_outer, seed=int(ss["secondary_outer_seed"]) + idx_c * 100,
            cohort=cohort if "HNSCC" in cid else None, device=dev,
        )
        peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[Phase4B] {cid:22s} | V={v_conf} | log10p_IUT={res_c['iut']['log10_p_iut_display']} | "  # noqa: E501
            f"dP+={res_c['median_delta_p_plus_vs_std']:+.4f} | "
            f"log10p_W={res_c['log10_p_wilcoxon_vs_std']} | fb={res_c['fallback_rate']:.3f} | "
            f"{time.perf_counter() - ts:.2f}s",
            flush=True,
        )
    if smoke:
        print("[Phase4B SMOKE] Temporal actions (last site):", site_results[_ALL_6[-1]]["temporal_action_distribution"], flush=True)  # noqa: E501

    holm = apply_holm_families(
        site_results,
        list(lock["cohorts"]["primary_safety_holm_family"]),
        list(lock["cohorts"]["primary_efficacy_holm_family"]),
        alpha_safety=float(ss["safety_holm_alpha_one_sided"]),
        alpha_efficacy=float(ss["efficacy_holm_alpha_two_sided"]),
    )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0  # noqa: E501
    elapsed = round(time.perf_counter() - t0, 3)

    tmp_ctx = tempfile.TemporaryDirectory() if smoke else None
    out_root = Path(tmp_ctx.name) if tmp_ctx is not None else REPO_ROOT
    p4_dir = out_root / "results" / "phase4"
    p4_dir.mkdir(parents=True, exist_ok=True)

    p_pil = p4_dir / "phase4b_h4_pilot_sizing.json"
    p_pri = p4_dir / "phase4b_h4_primary_safety_efficacy.json"
    p_r50 = p4_dir / "phase4b_h4_secondary_outer_r50.json"
    p_pil.write_text(json.dumps(pilot_sizing, indent=2) + "\n", encoding="utf-8")
    p_pri.write_text(
        json.dumps({**post_meta, "holm": holm, "sites": site_results}, indent=2) + "\n",
        encoding="utf-8",
    )
    p_r50.write_text(json.dumps(outer_r50_res, indent=2) + "\n", encoding="utf-8")

    if not smoke:
        git_sha, git_tree, src_clean = _git_out("rev-parse", "HEAD"), _git_out("rev-parse", "HEAD^{tree}"), _source_tree_clean()  # noqa: E501
        audit_obj = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "producing_git_sha": git_sha, "producing_git_tree_sha": git_tree,
            "git_sha": git_sha, "git_tree_sha": git_tree, "source_tree_clean": src_clean,
            "device": dev_name, "elapsed_sec": elapsed,
            "peak_vram_gb": round(peak_vram_gb, 6), "peak_rss_mb": round(peak_rss_mb, 2),
            **post_meta,
            "no_safe_action_summary": {
                k: {f: site_results[k].get(f, 0) for f in ("no_safe_action_count", "no_safe_action_rate", "residual_guard_breach_count", "residual_guard_breach_rate", "no_sched_feas_halt_count", "n_all_fail_oar_cap", "n_all_fail_comp_guard", "n_all_fail_sched_feas")}  # noqa: E501
                for k in site_results
            },
            "holm_summary": holm, "phase4b_pass": (peak_vram_gb < 4.5 and len(site_results) == 6),
        }
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        p_aud = AUDIT_DIR / "phase4b_h4_mpc_audit.json"
        p_aud.write_text(json.dumps(audit_obj, indent=2) + "\n", encoding="utf-8")
        man_obj = {
            "generated_utc": audit_obj["generated_utc"],
            "producing_git_sha": git_sha, "producing_git_tree_sha": git_tree,
            "source_tree_clean": src_clean, "source_files_sha256": _source_files_sha256(),
            "artifacts": {
                "phase4b_h4_mpc_audit_json": _lf_sha256(p_aud),
                "phase4b_h4_pilot_sizing_json": _lf_sha256(p_pil),
                "phase4b_h4_primary_safety_efficacy_json": _lf_sha256(p_pri),
                "phase4b_h4_secondary_outer_r50_json": _lf_sha256(p_r50),
            },
        }
        (p4_dir / "phase4b_handover_artifact_manifest.json").write_text(
            json.dumps(man_obj, indent=2) + "\n", encoding="utf-8"
        )
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    print(f"Phase 4B ({'SMOKE' if smoke else 'PROD'}) complete in {elapsed:.2f}s | VRAM={peak_vram_gb:.4f} GB", flush=True)  # noqa: E501
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RFIE Phase 4B H4 Adaptive MPC runner.")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test in temp dir.")
    args = parser.parse_args()
    return run_phase4b(smoke=bool(args.smoke))


if __name__ == "__main__":
    raise SystemExit(main())
