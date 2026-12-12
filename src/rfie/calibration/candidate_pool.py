"""Locked Phase 3 candidate pool loader with deterministic non-worsening preservation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from rfie.calibration.calibration_data import load_phase4a_input_lock
from rfie.config import REPO_ROOT
from rfie.physics.ntcp_cuda import load_ntcp_registry_specs
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.search.tier2_init import ScheduleGenome, genome_from_lists, standard_clinical_genome


@dataclass(frozen=True)
class CandidateSchedule:
    """Locked Phase 3 candidate schedule entry."""

    schedule_id: str
    site_config: str
    domain: str
    genome: ScheduleGenome
    source_tag: str
    pre_set_a_p_plus: float
    pre_set_a_log10_n: float


def load_locked_candidate_pools(
    lock_path: Path | None = None,
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    device: torch.device | None = None,
    pool_stats_out: dict[str, dict[str, int]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[CandidateSchedule]], dict[str, int]]:
    """Verify Phase 3 inputs & build pre-Set-A pools preserving non-worsening elites."""
    from rfie.calibration.posterior_eval_cuda import evaluate_oar_and_ott_once

    lock = load_phase4a_input_lock(lock_path)
    p3 = lock["phase3_inputs"]
    for k in ("tier1_pareto_seeds_parquet", "tier2_nsga3_pareto_fronts_parquet",
              "tier2_map_elites_summary_json"):
        p = REPO_ROOT / str(p3[k]["relpath"])
        if not p.is_file():
            raise RuntimeError(f"Missing Phase 3 input: {p}")
        raw_b = p.read_bytes()
        if p.suffix == ".json":
            raw_b = raw_b.replace(b"\r\n", b"\n")
        sha = hashlib.sha256(raw_b).hexdigest()
        if sha != str(p3[k]["sha256"]):
            raise RuntimeError(f"Phase 3 SHA-256 mismatch for {k}: {sha} != {p3[k]['sha256']}")

    t1 = pq.read_table(REPO_ROOT / str(p3["tier1_pareto_seeds_parquet"]["relpath"]))
    t2 = pq.read_table(REPO_ROOT / str(p3["tier2_nsga3_pareto_fronts_parquet"]["relpath"]))
    if int(t1.num_rows) != int(p3["tier1_pareto_seeds_parquet"]["row_count"]):
        raise RuntimeError("Tier 1 seed row count mismatch")
    if int(t2.num_rows) != int(p3["tier2_nsga3_pareto_fronts_parquet"]["row_count"]):
        raise RuntimeError("Tier 2 Pareto row count mismatch")

    by_cfg_pri: dict[str, dict[str, CandidateSchedule]] = {c: {} for c in CONFIG_SITE_MAP}
    exp_counts: dict[str, int] = {c: 0 for c in CONFIG_SITE_MAP}
    for tag, tbl in (("tier1", t1), ("tier2_nsga3", t2)):
        cols = {c: tbl.column(c).to_pylist() for c in (
            "schedule_id", "site_config", "domain", "p_plus_indep", "log10_n_surv", "payload_json"
        )}
        for i in range(int(tbl.num_rows)):
            cid = str(cols["site_config"][i])
            dom = str(cols["domain"][i])
            if dom != "primary_le_8Gy":
                exp_counts[cid] = exp_counts.get(cid, 0) + 1
                continue
            sid = str(cols["schedule_id"][i])
            pl = json.loads(str(cols["payload_json"][i]))
            g = genome_from_lists(pl["d"], pl["t"], pl["dr"])
            if float(np.max(g.doses)) > 8.0 + 1e-9:
                continue
            cand = CandidateSchedule(
                schedule_id=sid, site_config=cid, domain=dom, genome=g, source_tag=tag,
                pre_set_a_p_plus=float(cols["p_plus_indep"][i]),
                pre_set_a_log10_n=float(cols["log10_n_surv"][i]),
            )
            cur = by_cfg_pri[cid].get(sid)
            if cur is None or cand.pre_set_a_p_plus > cur.pre_set_a_p_plus:
                by_cfg_pri[cid][sid] = cand

    n_gen_cap = int(lock["candidate_pool_rule"].get("max_general_per_config", 128))
    n_nw_cap = int(lock["candidate_pool_rule"].get("max_non_worsening_per_config", 128))
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    pools: dict[str, list[CandidateSchedule]] = {}
    for cid, d_map in by_cfg_pri.items():
        ranked = sorted(
            d_map.values(),
            key=lambda c: (-c.pre_set_a_p_plus, c.pre_set_a_log10_n, c.schedule_id),
        )
        if ("HNSCC" in cid and cohort is None) or not ranked:
            pools[cid] = ranked[: (n_gen_cap + n_nw_cap)]
            if pool_stats_out is not None:
                pool_stats_out[cid] = {
                    "full_dedup": len(ranked), "strict_nw_full": 0,
                    "selected_nw": 0, "selected_total": len(pools[cid]),
                }
            continue
        g_std = standard_clinical_genome(cid)
        oar_res = evaluate_oar_and_ott_once(
            cid, [g_std, *(c.genome for c in ranked)],
            cohort=cohort if "HNSCC" in cid else None, stratum="Moderate_Sparing", device=device,
        )
        feas = oar_res["is_feasible"][1:]
        ott = oar_res["ott_days"]
        nw = feas & (ott[1:] <= float(ott[0]) + 1e-6)
        site_id = CONFIG_SITE_MAP[cid]
        for oid, arr in oar_res["oar_ntcps"].items():
            nw &= (arr[1:] <= min(specs[(site_id, oid)].tau, float(arr[0]) + 1e-6))
        top_gen = [ranked[i] for i in range(len(ranked)) if feas[i]][:n_gen_cap]
        top_nw = [ranked[i] for i in range(len(ranked)) if nw[i]][:n_nw_cap]
        seen: set[str] = set()
        merged: list[CandidateSchedule] = []
        for c in (*top_nw, *top_gen):
            if c.schedule_id not in seen:
                merged.append(c)
                seen.add(c.schedule_id)
        pools[cid] = merged
        if pool_stats_out is not None:
            pool_stats_out[cid] = {
                "full_dedup": len(ranked), "strict_nw_full": int(np.sum(nw)),
                "selected_nw": len(top_nw), "selected_total": len(merged),
            }
    return lock, pools, exp_counts
