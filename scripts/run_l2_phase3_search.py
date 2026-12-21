"""Level 2 Phase 3 CLI runner: exhaustive Block A1/A2/A3 + B catalog and Track A/B NSGA-III."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS, load_l2_cohort
from rfie.level2.l2_exhaustive_generator import (
    build_exhaustive_catalog,
    evaluate_and_archive_catalog,
)
from rfie.level2.l2_search_track_a_b import run_l2_track_nsga3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--configs", nargs="*", default=list(ALL_L2_CONFIGS))
    ap.add_argument("--pop-size", type=int, default=128)
    ap.add_argument("--n-gens", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    vault_dir = REPO_ROOT / "data" / "vault" / "level2"
    out_dir = REPO_ROOT / "results" / "level2"
    out_dir.mkdir(parents=True, exist_ok=True)
    pop_sz = 16 if args.smoke else args.pop_size
    n_gens = 2 if args.smoke else args.n_gens

    results: dict[str, Any] = {"smoke": bool(args.smoke), "device": str(dev), "configs": {}}
    for cid in args.configs:
        cohort = load_l2_cohort(cid, dev)
        cat = build_exhaustive_catalog(cid, smoke=args.smoke)
        pq_name = f"tier1_exhaustive_{cid}{'_smoke' if args.smoke else ''}.parquet"
        t1_sum = evaluate_and_archive_catalog(cohort, cat, vault_dir / pq_name)
        tr_a = run_l2_track_nsga3(cohort, track="A", pop_size=pop_sz, n_gens=n_gens)
        tr_b = run_l2_track_nsga3(cohort, track="B", pop_size=pop_sz, n_gens=n_gens)
        results["configs"][cid] = {
            "n_patients": cohort.n_patients, "data_source": cohort.data_source,
            "tier1_exhaustive": t1_sum, "track_a": tr_a, "track_b": tr_b,
        }
        print(
            f"[{cid}] N={cohort.n_patients} T1={t1_sum['total_evaluated']} "
            f"(feas={t1_sum['feasible_count']}) ME_A={tr_a['map_elites_cells']} "
            f"ME_B={tr_b['map_elites_cells']}",
            flush=True,
        )

    peak_vram = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0
    )
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    results["peak_vram_gb"] = round(peak_vram, 4)
    out_p = Path(out_dir / ("l2_phase3_smoke.json" if args.smoke else "l2_phase3_search_summary.json"))  # noqa: E501
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"L2 Phase 3 done in {results['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
