"""Phase 3 Step 2 Runner: Tier 2 NSGA-III, 800-Cell MAP-Elites, Convex & Lens 3 Iso-TCP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from rfie.config import AUDIT_DIR, REPO_ROOT
from rfie.ledger.schedule_vault import ScheduleVault
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort, load_openkbp_hnscc_cohort
from rfie.search.lens3_isotcp import run_lens3_isotcp_suite
from rfie.search.map_elites_and_cvx import (
    run_convex_benchmark_all_configs,
    run_map_elites_config_domain,
)
from rfie.search.nsga3_search import run_nsga3_config_domain
from rfie.search.tier2_eval import ConfigGpuContext
from rfie.search.tier2_init import ScheduleGenome, load_verified_tier1_seeds

_ALL_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_DOMAINS: tuple[str, ...] = ("primary_le_8Gy", "exploratory_gt_8Gy")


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
    for sub in ("physics", "search", "ledger"):
        files.extend(sorted((REPO_ROOT / "src" / "rfie" / sub).rglob("*.py")))
    files.append(REPO_ROOT / "scripts" / "run_phase3_step2_tier2.py")
    return {p.relative_to(REPO_ROOT).as_posix(): _lf_sha256(p) for p in sorted(set(files))}


def _write_pareto_parquet(elites: list[dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list[Any]] = {
        "schedule_id": [], "site_config": [], "domain": [], "n_active": [],
        "ott_days": [], "max_dose_gy": [], "tcp_eot": [], "log10_n_surv": [],
        "p_plus_indep": [], "max_oar_ntcp": [], "n47_p_plus_mean": [],
        "n47_feas_frac": [], "payload_json": [],
    }
    for e in elites:
        g: ScheduleGenome = e["genome"]
        pl = {
            "d": [round(float(x), 6) for x in g.doses],
            "t": [round(float(x), 6) for x in g.to_start_times()],
            "dr": [round(float(x), 4) for x in g.dose_rates],
        }
        cols["schedule_id"].append(str(e["schedule_id"]))
        cols["site_config"].append(str(e["site_config"]))
        cols["domain"].append(str(e["domain"]))
        cols["n_active"].append(int(e["n_active"]))
        cols["ott_days"].append(float(e["ott_days"]))
        cols["max_dose_gy"].append(float(e["max_dose_gy"]))
        cols["tcp_eot"].append(float(e["tcp_eot"]))
        cols["log10_n_surv"].append(float(e["log10_n_surv"]))
        cols["p_plus_indep"].append(float(e["p_plus_indep"]))
        cols["max_oar_ntcp"].append(float(e["max_oar_ntcp"]))
        cols["n47_p_plus_mean"].append(
            float(e["n47_p_plus_mean"]) if e["n47_p_plus_mean"] is not None else float("nan")
        )
        cols["n47_feas_frac"].append(
            float(e["n47_feas_frac"]) if e["n47_feas_frac"] is not None else float("nan")
        )
        cols["payload_json"].append(json.dumps(pl, separators=(",", ":"), sort_keys=True))
    tbl = pa.Table.from_pydict(cols)
    pq.write_table(tbl, str(out_path), compression="snappy")
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


def _write_lens3_csv(rows: list[dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return hashlib.sha256(b"").hexdigest()
    keys = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return _lf_sha256(out_path)


def run_step2(smoke: bool = False) -> int:
    """Execute Phase 3 Step 2 (production or --smoke integration check)."""
    t_all = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        _ = torch.zeros(1, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)
    proc = psutil.Process(os.getpid())
    peak_rss_mb = float(proc.memory_info().rss) / (1024.0**2)

    lock, seeds_rows = load_verified_tier1_seeds()
    cohort: OpenKbpHnsccCohort | None = None
    kbp_path = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
    if kbp_path.is_file():
        cohort = load_openkbp_hnscc_cohort(kbp_path, device=dev)

    tmp_ctx = tempfile.TemporaryDirectory() if smoke else None
    base_out = Path(tmp_ctx.name) if tmp_ctx is not None else REPO_ROOT
    v_dir = base_out / "data" / "vault" / "phase3_tier2"
    if v_dir.exists():
        shutil.rmtree(v_dir)

    configs_run = _ALL_CONFIGS
    seeds = (42,) if smoke else (42, 101, 202, 303, 404)
    pop_sz = 16 if smoke else 512
    min_g, max_g = (2, 2) if smoke else (100, 400)
    me_bs, me_nb = (64, 2) if smoke else (4000, 50)
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    print(
        f"[Step2] Starting ({'SMOKE' if smoke else 'PROD'}) on {dev_name} | "
        f"configs={len(configs_run)} | P={pop_sz} | gens={min_g}..{max_g}",
        flush=True,
    )

    nsga_summaries: dict[str, Any] = {}
    me_summaries: dict[str, Any] = {}
    all_elites: list[dict[str, Any]] = []
    champs_by_cfg: dict[str, ScheduleGenome] = {}

    with ScheduleVault(v_dir, flush_every=50_000) as vault:
        for ci, cid in enumerate(configs_run):
            ctx = ConfigGpuContext(cid, cohort, dev)
            nsga_summaries[cid] = {}
            me_summaries[cid] = {}
            for dom in _DOMAINS:
                print(f"[Step2] {cid} / {dom}: NSGA-III start...", flush=True)
                n_res = run_nsga3_config_domain(
                    ctx, dom, seeds_rows, seeds=seeds, pop_size=pop_sz,
                    min_gen=min_g, max_gen=max_g, vault=vault,
                )
                elites = n_res.pop("elites")
                all_elites.extend(elites)
                nsga_summaries[cid][dom] = n_res
                if dom == "primary_le_8Gy" and elites:
                    best_e = max(
                        elites,
                        key=lambda r: (r["p_plus_indep"], -r["log10_n_surv"], r["schedule_id"]),
                    )
                    champs_by_cfg[cid] = best_e["genome"]
                me_res = run_map_elites_config_domain(
                    ctx, dom, seeds_rows, elites, config_index=ci,
                    batch_size=me_bs, n_batches=me_nb, vault=vault,
                )
                me_summaries[cid][dom] = me_res
                vram_now = (
                    float(torch.cuda.max_memory_allocated(dev) / (1024**3))
                    if dev.type == "cuda" else 0.0
                )
                print(
                    f"[Step2] {cid} / {dom} done: gens={n_res['gens_run']} "
                    f"({n_res['stop_reason']}) elites={n_res['feasible_elite_count']} "
                    f"ME_cells={me_res['occupied_cells']} VRAM={vram_now:.3f}GB",
                    flush=True,
                )
            peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))

        vault_summary = vault.query_summary()
        vault_cm = vault.export_committed_manifest()
        vault_run_id = vault._run_id

    print("[Step2] Running Convex Benchmark & Lens 3 Dynamic Iso-TCP...", flush=True)
    cvx_res = run_convex_benchmark_all_configs(cohort, device=torch.device("cpu"), smoke=smoke)
    lens3_rows = run_lens3_isotcp_suite(
        champs_by_cfg, cohort=cohort, device=torch.device("cpu"),
        configs=_ALL_CONFIGS, smoke=smoke,
    )

    p3_out = base_out / "results" / "phase3"
    p3_out.mkdir(parents=True, exist_ok=True)
    pareto_p = p3_out / "tier2_nsga3_pareto_fronts.parquet"
    me_p = p3_out / "tier2_map_elites_summary.json"
    l3_p = p3_out / "lens3_dynamic_isotcp_summary.csv"
    pareto_sha = _write_pareto_parquet(all_elites, pareto_p)
    me_p.write_text(json.dumps(me_summaries, indent=2) + "\n", encoding="utf-8")
    lens3_sha = _write_lens3_csv(lens3_rows, l3_p)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    )
    elapsed = round(time.perf_counter() - t_all, 3)

    if not smoke:
        git_sha = _git_out("rev-parse", "HEAD")
        git_tree = _git_out("rev-parse", "HEAD^{tree}")
        src_clean = _source_tree_clean()
        audit_obj = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": git_sha, "git_tree_sha": git_tree, "source_tree_clean": src_clean,
            "uncertainty_regime": "NOMINAL_FIXED_MLE_EXPLORATORY_SEARCH_NOT_POSTERIOR_VALIDATED",
            "hv_estimator": "QMC_Sobol_32768",
            "consumed_tier1_seeds_sha256": lock["seed_sha256"],
            "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
            "elapsed_sec": elapsed, "peak_vram_gb": round(peak_vram_gb, 6),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "vault_summary": vault_summary,
            "nsga3": nsga_summaries, "map_elites": me_summaries,
            "convex_benchmark": cvx_res, "lens3_row_count": len(lens3_rows),
            "step2_pass": (
                peak_vram_gb < 4.5 and len(all_elites) > 0 and len(lens3_rows) > 0
            ),
        }
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        (AUDIT_DIR / "phase3_step2_tier2_audit.json").write_text(
            json.dumps(audit_obj, indent=2) + "\n", encoding="utf-8"
        )
        manifest_obj = {
            "generated_utc": audit_obj["generated_utc"],
            "producing_git_sha": git_sha, "producing_git_tree_sha": git_tree,
            "source_tree_clean": src_clean, "source_files_sha256": _source_files_sha256(),
            "uncertainty_regime": "NOMINAL_FIXED_MLE_EXPLORATORY_SEARCH_NOT_POSTERIOR_VALIDATED",
            "consumed_tier1_seeds_sha256": lock["seed_sha256"],
            "run_id": vault_run_id,
            "artifacts": {
                "tier2_nsga3_pareto_fronts_parquet": {
                    "relpath": "results/phase3/tier2_nsga3_pareto_fronts.parquet",
                    "sha256": pareto_sha, "row_count": len(all_elites),
                },
                "lens3_dynamic_isotcp_summary_csv": {
                    "relpath": "results/phase3/lens3_dynamic_isotcp_summary.csv",
                    "sha256": lens3_sha, "row_count": len(lens3_rows),
                },
            },
            "schedule_vault_artifact": {
                "vault_relpath": "data/vault/phase3_tier2",
                **vault_summary,
                "committed_chunk_count": vault_cm["committed_chunk_count"],
                "vault_merkle_sha256": vault_cm["vault_merkle_sha256"],
            },
        }
        (p3_out / "tier2_handover_artifact_manifest.json").write_text(
            json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8"
        )
    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    print(
        f"Phase 3 Step 2 ({'SMOKE' if smoke else 'PROD'}) complete in {elapsed:.2f}s | "
        f"elites={len(all_elites)} | vault_rows={vault_summary['total_rows']} | "
        f"VRAM={peak_vram_gb:.4f} GB"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RFIE Phase 3 Step 2 Tier 2 & Lens 3 runner.")
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke integration test.")
    args = parser.parse_args()
    return run_step2(smoke=bool(args.smoke))


if __name__ == "__main__":
    raise SystemExit(main())
