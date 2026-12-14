"""Phase 5 Runner: Global Sensitivity, NTCP/LQL/W95_5 Audits, Geometry, & Figures."""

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
from rfie.search.tier2_init import ScheduleGenome, genome_from_lists
from rfie.stats.geometry_sensitivity import (
    run_independent_tier_b_geometry_sensitivity,
    run_openkbp_n167_3oar_sensitivity,
)
from rfie.stats.global_sensitivity import run_4site_global_sensitivity
from rfie.stats.ntcp_and_lql_audits import ALL_6_CONFIGS, run_ntcp_lql_w95_5_audits
from rfie.viz.publication_figures import generate_all_publication_figures
from rfie.viz.results_ledger import build_master_results_summary


def _lf_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix in (".json", ".csv"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _verify_phase5_lock() -> dict[str, Any]:
    lp = REPO_ROOT / "results" / "phase5" / "phase5_input_lock.json"
    if not lp.is_file():
        raise RuntimeError(f"Missing Phase 5 input lock: {lp}")
    lock = dict(json.loads(lp.read_text(encoding="utf-8")))
    for k, meta in lock["consumed_inputs"].items():
        p = REPO_ROOT / str(meta["relpath"])
        if not p.is_file():
            raise RuntimeError(f"Missing Phase 5 consumed input {k}: {p}")
        sha = _lf_sha256(p)
        if sha != str(meta["sha256"]):
            raise RuntimeError(f"Phase 5 SHA-256 mismatch for {k}: {sha} != {meta['sha256']}")
    return lock


def _load_locked_genomes() -> tuple[dict[str, ScheduleGenome], dict[str, ScheduleGenome]]:
    locked = json.loads(
        (REPO_ROOT / "results" / "phase4" / "phase4a_locked_setA_candidates.json").read_text(encoding="utf-8")  # noqa: E501
    )
    h1b_ids: dict[str, str] = {}
    h1a_ids: dict[str, str] = {}
    for cid in ALL_6_CONFIGS:
        k = "2B_NSCLC_Huang_CRT__Moderate_Sparing" if cid == "2B_NSCLC_Huang_CRT" else cid
        h1b_ids[cid] = str(locked[k]["h1b_champion_id"])
        cands = locked[k]["h1a_candidate_ids"]
        h1a_ids[cid] = str(cands[1] if len(cands) > 1 else h1b_ids[cid])

    need = set(h1b_ids.values()) | set(h1a_ids.values())
    by_sid: dict[str, ScheduleGenome] = {}
    for rel in (
        "results/phase3/tier1_pareto_seeds.parquet",
        "results/phase3/tier2_nsga3_pareto_fronts.parquet",
    ):
        tbl = pq.read_table(REPO_ROOT / rel, columns=["schedule_id", "payload_json"])
        for sid, pl_s in zip(
            tbl.column("schedule_id").to_pylist(), tbl.column("payload_json").to_pylist(), strict=True  # noqa: E501
        ):
            if sid in need and sid not in by_sid:
                pl = json.loads(str(pl_s))
                by_sid[sid] = genome_from_lists(pl["d"], pl["t"], pl["dr"])
    return {c: by_sid[s] for c, s in h1b_ids.items()}, {c: by_sid[s] for c, s in h1a_ids.items()}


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


def _source_files_sha256() -> dict[str, str]:
    files: list[Path] = []
    for sub in ("physics", "calibration", "simulation", "stats", "viz"):
        files.extend(sorted((REPO_ROOT / "src" / "rfie" / sub).rglob("*.py")))
    files.append(REPO_ROOT / "scripts" / "run_phase5_sensitivity_and_viz.py")
    return {p.relative_to(REPO_ROOT).as_posix(): _lf_sha256(p) for p in sorted(set(files))}


def run_phase5(*, smoke: bool = False) -> int:
    """Execute Phase 5 sensitivity audits, figures, & master ledger (prod or --smoke)."""
    t0 = time.perf_counter()
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        _ = torch.zeros(1, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = float(proc.memory_info().rss) / (1024.0**2)
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"

    lock = _verify_phase5_lock()
    gs_cfg = lock["global_sensitivity"]
    nt_cfg = lock["ntcp_and_lql_audits"]
    ge_cfg = lock["geometry_sensitivity"]

    h1b_g, h1a_g = _load_locked_genomes()
    cohort: OpenKbpHnsccCohort | None = None
    kbp_path = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
    if kbp_path.is_file():
        cohort = load_openkbp_hnscc_cohort(kbp_path, device=dev)

    print(f"[Phase5] Starting ({'SMOKE' if smoke else 'PROD'}) on {dev_name}", flush=True)
    t_gs = time.perf_counter()
    global_sens = run_4site_global_sensitivity(
        h1a_g, cohort=cohort,
        n_sobol=16 if smoke else int(gs_cfg["n_sobol_base"]),
        r_morris=6 if smoke else int(gs_cfg["r_morris"]),
        n_boot=200 if smoke else 2000,
        sobol_seed=int(gs_cfg["sobol_seed"]), morris_seed=int(gs_cfg["morris_seed"]), device=dev,
    )
    pos_str = ", ".join(
        f"{c}={v['morris_delta_p_plus']['pos_step_frac']:.2f}"
        for c, v in global_sens["sites"].items()
    )
    print(f"[Phase5] Global Sensitivity (Sobol+Morris)={time.perf_counter() - t_gs:.2f}s | pos_step_frac: {pos_str}", flush=True)  # noqa: E501

    t_nl = time.perf_counter()
    ntcp_lql = run_ntcp_lql_w95_5_audits(
        h1b_g, h1a_g, cohort=cohort,
        n_outer=16 if smoke else int(nt_cfg["level1_n_outer"]),
        smoke=smoke, device=dev,
    )
    print(f"[Phase5] NTCP Sweeps + LQL + W95/5={time.perf_counter() - t_nl:.2f}s", flush=True)

    t_ge = time.perf_counter()
    geom_sens = {
        "independent_tier_b": run_independent_tier_b_geometry_sensitivity(
            h1b_g, h1a_g, v_geom=128 if smoke else int(ge_cfg["v_geom"]),
            seed=int(ge_cfg["geom_seed"]), device=dev,
        ),
        "openkbp_n167_3oar": run_openkbp_n167_3oar_sensitivity(
            h1b_g["1A_HNSCC_Pure"], h1a_g["1A_HNSCC_Pure"], device=dev
        ),
    }
    print(f"[Phase5] Geometry Sensitivity={time.perf_counter() - t_ge:.2f}s", flush=True)

    tmp_ctx = tempfile.TemporaryDirectory() if smoke else None
    out_root = Path(tmp_ctx.name) if tmp_ctx is not None else REPO_ROOT
    p5_dir = out_root / "results" / "phase5"
    fig_dir = p5_dir / "figures"
    p5_dir.mkdir(parents=True, exist_ok=True)

    fig_files = generate_all_publication_figures(fig_dir, global_sens, ntcp_lql, geom_sens)
    master = build_master_results_summary(global_sens, ntcp_lql, geom_sens, fig_files)

    p_gs = p5_dir / "phase5_global_sensitivity.json"
    p_nl = p5_dir / "phase5_ntcp_lql_w95_5.json"
    p_ge = p5_dir / "phase5_geometry_sensitivity.json"
    p_sum = p5_dir / "results_summary.json"
    p_gs.write_text(json.dumps(global_sens, indent=2) + "\n", encoding="utf-8")
    p_nl.write_text(json.dumps(ntcp_lql, indent=2) + "\n", encoding="utf-8")
    p_ge.write_text(json.dumps(geom_sens, indent=2) + "\n", encoding="utf-8")
    p_sum.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")

    peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))
    peak_vram_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0  # noqa: E501
    elapsed = round(time.perf_counter() - t0, 3)

    if not smoke:
        git_sha, git_tree, src_clean = _git_out("rev-parse", "HEAD"), _git_out("rev-parse", "HEAD^{tree}"), _source_tree_clean()  # noqa: E501
        audit_obj = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "producing_git_sha": git_sha, "producing_git_tree_sha": git_tree,
            "git_sha": git_sha, "git_tree_sha": git_tree, "source_tree_clean": src_clean,
            "device": dev_name, "elapsed_sec": elapsed,
            "peak_vram_gb": round(peak_vram_gb, 6), "peak_rss_mb": round(peak_rss_mb, 2),
            "figures": fig_files, "phase5_pass": (peak_vram_gb < 4.5 and len(fig_files) == 5),
        }
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        p_aud = AUDIT_DIR / "phase5_sensitivity_viz_audit.json"
        p_aud.write_text(json.dumps(audit_obj, indent=2) + "\n", encoding="utf-8")
        man_obj = {
            "generated_utc": audit_obj["generated_utc"],
            "producing_git_sha": git_sha, "producing_git_tree_sha": git_tree,
            "source_tree_clean": src_clean, "source_files_sha256": _source_files_sha256(),
            "artifacts": {
                "phase5_sensitivity_viz_audit_json": _lf_sha256(p_aud),
                "phase5_global_sensitivity_json": _lf_sha256(p_gs),
                "phase5_ntcp_lql_w95_5_json": _lf_sha256(p_nl),
                "phase5_geometry_sensitivity_json": _lf_sha256(p_ge),
                "results_summary_json": _lf_sha256(p_sum),
            },
        }
        (p5_dir / "phase5_handover_artifact_manifest.json").write_text(
            json.dumps(man_obj, indent=2) + "\n", encoding="utf-8"
        )
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    print(f"Phase 5 ({'SMOKE' if smoke else 'PROD'}) complete in {elapsed:.2f}s | VRAM={peak_vram_gb:.4f} GB", flush=True)  # noqa: E501
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RFIE Phase 5 sensitivity & viz runner.")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test in temp dir.")
    args = parser.parse_args()
    return run_phase5(smoke=bool(args.smoke))


if __name__ == "__main__":
    raise SystemExit(main())
