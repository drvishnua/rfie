"""Multi-objective Pareto non-dominated sorting and Tier 1 Pareto seed export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def pareto_indices_multiobj(obj: np.ndarray, feas: np.ndarray) -> list[int]:
    """Return exact non-dominated indices minimizing all columns of `obj` over `feas`."""
    f_idx = np.flatnonzero(feas)
    if f_idx.size == 0:
        return []
    sub = obj[f_idx]
    # Lexicographic sort ascending by col 0, col 1, ..., col M-1.
    order = np.lexsort([sub[:, c] for c in range(sub.shape[1] - 1, -1, -1)])
    sorted_idx = f_idx[order]
    sorted_sub = sub[order]

    front_indices: list[int] = []
    # Pre-allocated buffer of non-dominated objective vectors for fast vectorized checks.
    front_buf = np.empty((sorted_sub.shape[0], sorted_sub.shape[1]), dtype=np.float64)
    n_front = 0

    for i in range(sorted_sub.shape[0]):
        row = sorted_sub[i]
        if n_front > 0:
            active = front_buf[:n_front]
            le_all = np.all(active <= row, axis=1)
            # Strict dominance: <= on all objectives and < on at least one.
            if np.any(le_all) and np.any(np.any(active[le_all] < row, axis=1)):
                continue
        front_buf[n_front] = row
        n_front += 1
        front_indices.append(int(sorted_idx[i]))
    return front_indices


def export_pareto_seeds_parquet(
    rows: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Write Primary and Exploratory Pareto elite seeds to `tier1_pareto_seeds.parquet`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("schedule_id", pa.string()),
            ("site_config", pa.string()),
            ("domain", pa.string()),
            ("n_active", pa.int32()),
            ("ott_days", pa.float64()),
            ("max_dose_gy", pa.float64()),
            ("tcp_eot", pa.float64()),
            ("log10_n_surv", pa.float64()),
            ("p_plus_indep", pa.float64()),
            ("max_oar_ntcp", pa.float64()),
            ("feasible_frac_78", pa.float64()),
            ("payload_json", pa.string()),
        ]
    )
    if not rows:
        table = pa.Table.from_pylist([], schema=schema)
    else:
        table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path, compression="zstd")
    return out_path


def build_pareto_summary_and_seeds(
    *,
    configs: tuple[str, ...],
    n_active: np.ndarray,
    ott_days: np.ndarray,
    max_dose_gy: np.ndarray,
    is_primary: np.ndarray,
    sched_ids_all: list[str],
    base_json_all: list[dict[str, Any]],
    res_tcp: dict[str, np.ndarray],
    res_log10_n: dict[str, np.ndarray],
    res_pplus: dict[str, np.ndarray],
    res_maxntcp: dict[str, np.ndarray],
    res_oars: dict[str, np.ndarray],
    res_feas: dict[str, np.ndarray],
    hnscc_feas_frac78: dict[str, np.ndarray],
    hnscc_feas_all78: dict[str, np.ndarray],
    hnscc_feas_cmean: dict[str, np.ndarray],
    hnscc_feas_pt139: dict[str, np.ndarray],
    hnscc_feas_frac47: dict[str, np.ndarray],
    hnscc_pplus_n47: dict[str, np.ndarray],
    stratum_feas_counts: dict[str, dict[str, int]],
    seeds_out_path: Path,
) -> tuple[dict[str, Any], int]:
    """Extract multi-objective Pareto fronts, champions, and export Parquet seeds."""
    n_tot = int(n_active.shape[0])
    pareto_summary: dict[str, Any] = {}
    seed_rows: list[dict[str, Any]] = []
    for cid in configs:
        obj_mat = np.column_stack([res_log10_n[cid], res_oars[cid], ott_days])
        prim_idx = pareto_indices_multiobj(obj_mat, res_feas[cid] & is_primary)
        exp_idx = pareto_indices_multiobj(obj_mat, res_feas[cid] & (~is_primary))
        for dom_label, idx_list in (("primary_le_8Gy", prim_idx), ("exploratory_gt_8Gy", exp_idx)):
            for gi in idx_list:
                f78 = (
                    float(hnscc_feas_frac78[cid][gi])
                    if cid in hnscc_feas_frac78
                    else (1.0 if res_feas[cid][gi] else 0.0)
                )
                seed_obj = dict(base_json_all[gi])
                seed_obj["log10_n_surv"] = round(float(res_log10_n[cid][gi]), 6)
                if cid in hnscc_feas_frac78:
                    seed_obj["feasible_frac_78"] = round(f78, 6)
                seed_rows.append({
                    "schedule_id": sched_ids_all[gi], "site_config": cid, "domain": dom_label,
                    "n_active": int(n_active[gi]), "ott_days": float(ott_days[gi]),
                    "max_dose_gy": float(max_dose_gy[gi]),
                    "tcp_eot": float(res_tcp[cid][gi]),
                    "log10_n_surv": float(res_log10_n[cid][gi]),
                    "p_plus_indep": float(res_pplus[cid][gi]),
                    "max_oar_ntcp": float(res_maxntcp[cid][gi]), "feasible_frac_78": f78,
                    "payload_json": json.dumps(seed_obj, separators=(",", ":"), sort_keys=True),
                })

        def _select_champ(
            mask_arr: np.ndarray, c_dom: str, c_id: str = cid
        ) -> dict[str, Any] | None:
            f_sub = np.flatnonzero(mask_arr)
            if f_sub.size == 0:
                return None
            order = np.lexsort((-res_log10_n[c_id][f_sub], res_pplus[c_id][f_sub]))
            best_i = int(f_sub[int(order[-1])])
            return {
                "schedule_id": sched_ids_all[best_i], "domain": c_dom,
                "n_active": int(n_active[best_i]),
                "ott_days": round(float(ott_days[best_i]), 4),
                "max_dose_gy": float(max_dose_gy[best_i]),
                "dose_pattern_gy": list(base_json_all[best_i]["d"]),
                "tcp_eot": round(float(res_tcp[c_id][best_i]), 6),
                "log10_n_surv": round(float(res_log10_n[c_id][best_i]), 6),
                "p_plus_indep": round(float(res_pplus[c_id][best_i]), 6),
                "max_oar_ntcp": round(float(res_maxntcp[c_id][best_i]), 6),
                "feasible_frac_78": round(float(hnscc_feas_frac78[c_id][best_i]), 6)
                if c_id in hnscc_feas_frac78 else None,
                "feasible_frac_47": round(float(hnscc_feas_frac47[c_id][best_i]), 6)
                if c_id in hnscc_feas_frac47 else None,
                "p_plus_indep_n47_mean": round(float(hnscc_pplus_n47[c_id][best_i]), 6)
                if c_id in hnscc_pplus_n47 else None,
                "benchmark_scope_note": (
                    "Descriptive in-cohort Tier 1 benchmark on N=31 S_std-feasible OpenKBP subset "
                    "(not external validation)"
                    if c_id in hnscc_feas_frac78
                    else "Descriptive Tier 1 benchmark on Tier B Moderate_Sparing archetype"
                ),
            }

        f_all = np.flatnonzero(res_feas[cid])
        champ = _select_champ(res_feas[cid] & is_primary, "primary_le_8Gy")
        exp_champ = _select_champ(res_feas[cid] & (~is_primary), "exploratory_gt_8Gy")
        pareto_summary[cid] = {
            "total_evaluated": n_tot,
            "n_pareto_objectives": int(obj_mat.shape[1]),
            "feasible_total": int(f_all.size),
            "feasible_primary": int((res_feas[cid] & is_primary).sum()),
            "feasible_exploratory": int((res_feas[cid] & (~is_primary)).sum()),
            "feasible_count_n31_matched": int(f_all.size) if cid in hnscc_feas_frac78 else None,
            "feasible_count_pt139": (
                int(hnscc_feas_pt139[cid].sum()) if cid in hnscc_feas_pt139 else None
            ),
            "feasible_count_all78": (
                int(hnscc_feas_all78[cid].sum()) if cid in hnscc_feas_all78 else None
            ),
            "feasible_count_cohort_mean": (
                int(hnscc_feas_cmean[cid].sum()) if cid in hnscc_feas_cmean else None
            ),
            "pareto_front_primary_count": len(prim_idx),
            "pareto_front_exploratory_count": len(exp_idx),
            "top_p_plus_champion": champ,
            "top_exploratory_champion": exp_champ,
            "strata_feasible_counts": stratum_feas_counts.get(cid),
        }

    export_pareto_seeds_parquet(seed_rows, seeds_out_path)
    return pareto_summary, len(seed_rows)
