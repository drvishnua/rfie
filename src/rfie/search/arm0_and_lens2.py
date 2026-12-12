"""Phase 3 Step 1: Arm 0 Reference Baselines (6 Configs + OpenKBP N=78) & Lens 2 H2b Surface."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from torch import Tensor

from rfie.config import REPO_ROOT
from rfie.physics import (
    CONFIG_SITE_MAP,
    evaluate_config_cuda,
    make_mon_fri_schedule_tensors,
    solve_dual_n0_operating_points,
    solve_h2b_projection_cuda,
    solve_w95_5_window_cuda,
    verify_h2b_distinct_singularity_cuda,
)

OPENKBP_PRIMARY_PARQUET: Path = (
    REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
)
_OPENKBP_OARS: tuple[str, ...] = ("spinal_cord", "brainstem", "parotid_contralateral", "larynx")
_TIER_B_STRATA: tuple[str, ...] = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
_SITE_STD_NFX: dict[str, int] = {"HNSCC": 35, "NSCLC": 30, "PROSTATE": 39, "GBM": 30}


@dataclass(frozen=True)
class OpenKbpHnsccCohort:
    """Real OpenKBP N=78 complete-contour HNSCC cohort DVH tensors."""

    case_ids: list[str]
    s_by_oar: dict[str, Tensor]  # each [78, 20]
    v_by_oar: dict[str, Tensor]  # each [78, 20]
    d003cc_s_by_oar: dict[str, Tensor]  # cord & brainstem [78]
    median_case_idx: int


def load_openkbp_hnscc_cohort(
    parquet_path: Path | None = None,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> OpenKbpHnsccCohort:
    """Load N=78 OpenKBP 20-bin DVHs strictly from openkbp_hnscc_20bin_dvhs.parquet."""
    path = parquet_path or OPENKBP_PRIMARY_PARQUET
    if "phase5_3oar_sensitivity" in path.name:
        raise ValueError("Phase 5 3-OAR sensitivity cohort cannot be used in Phase 3")
    tbl = pq.read_table(path)
    case_ids = [str(x) for x in tbl["case_id"].to_pylist()]
    if len(case_ids) != 78:
        raise ValueError(f"Expected 78 OpenKBP cases, found {len(case_ids)}")

    dev = device or torch.device("cpu")
    s_lists: dict[str, list[list[float]]] = {o: [] for o in _OPENKBP_OARS}
    v_lists: dict[str, list[list[float]]] = {o: [] for o in _OPENKBP_OARS}
    d003_lists: dict[str, list[float]] = {"spinal_cord": [], "brainstem": []}
    parotid_means: list[float] = []

    for raw_json in tbl["oars_json"].to_pylist():
        oars = json.loads(raw_json)
        for o in _OPENKBP_OARS:
            s_lists[o].append([float(x) for x in oars[o]["s_Ok"]])
            v_lists[o].append([float(x) for x in oars[o]["v_Ok"]])
        parotid_means.append(float(oars["parotid_contralateral"]["mean_dose_raw_gy"]))
        for o in ("spinal_cord", "brainstem"):
            d_ptv_ref = float(oars[o]["d003cc_raw_gy"])
            s_max = max(float(x) for x in oars[o]["s_Ok"])
            d003_lists[o].append(min(1.5, max(s_max, d_ptv_ref / 70.0)))

    sorted_idx = sorted(range(len(case_ids)), key=lambda i: parotid_means[i])
    med_idx = sorted_idx[len(sorted_idx) // 2]
    return OpenKbpHnsccCohort(
        case_ids=case_ids,
        s_by_oar={o: torch.tensor(s_lists[o], dtype=dtype, device=dev) for o in _OPENKBP_OARS},
        v_by_oar={o: torch.tensor(v_lists[o], dtype=dtype, device=dev) for o in _OPENKBP_OARS},
        d003cc_s_by_oar={
            o: torch.tensor(d003_lists[o], dtype=dtype, device=dev)
            for o in ("spinal_cord", "brainstem")
        },
        median_case_idx=med_idx,
    )


def _std_schedule(site: str, dev: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    d_1d, gaps, dr_1d = make_mon_fri_schedule_tensors(_SITE_STD_NFX[site], device=dev)
    t_1d = torch.zeros_like(d_1d)
    if d_1d.shape[0] > 1:
        t_1d[1:] = torch.cumsum(d_1d[:-1] / dr_1d[:-1] + gaps, dim=0)
    return d_1d, t_1d, dr_1d, gaps


def compute_s_std_n31_n47_indices(
    cohort: OpenKbpHnsccCohort, specs: dict[tuple[str, str], Any], dev: torch.device,
) -> tuple[Tensor, Tensor]:
    """Return (n31_s_std_feasible_idx, n47_s_std_infeasible_idx) on dev."""
    d_s, t_s, dr_s, _ = _std_schedule("HNSCC", dev)
    s_feas = torch.ones((cohort.s_by_oar["spinal_cord"].shape[0],), dtype=torch.bool, device=dev)
    for idx in range(len(cohort.case_ids)):
        cdvh = {o: (cohort.s_by_oar[o][idx], cohort.v_by_oar[o][idx]) for o in _OPENKBP_OARS}
        res = evaluate_config_cuda("1A_HNSCC_Pure", d_s, t_s, dr_s, custom_dvhs=cdvh)
        s_feas[idx] = bool(res.is_feasible[0].item())
    return (
        torch.nonzero(s_feas, as_tuple=False).squeeze(-1),
        torch.nonzero(~s_feas, as_tuple=False).squeeze(-1),
    )


def run_arm0_baselines(
    cohort: OpenKbpHnsccCohort,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate Arm 0 standard clinical schedules across all 6 configs, W_95/5, and Arm A/B."""
    dev = device or torch.device("cpu")
    configs_summary: dict[str, Any] = {}
    operating_points: dict[str, Any] = {}

    for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
        d1, t1, dr1, _ = _std_schedule(site, dev)
        ops = solve_dual_n0_operating_points(site, d1, t1, dr1)
        operating_points[site] = [
            {
                "arm": op.arm, "label": op.label,
                "n0_value": float(op.n0_values[0].item()),
                "was_clipped": bool(op.was_clipped[0].item()),
                "flag": op.flag,
                "achieved_baseline_tcp": round(float(op.achieved_baseline_tcp[0].item()), 6),
            }
            for op in ops
        ]

    # 1A & 1B across all N=78 OpenKBP cases, split into N=31 S_std-feasible & N=47 infeasible.
    d_hn, t_hn, dr_hn, g_hn = _std_schedule("HNSCC", dev)
    med_parotid = cohort.median_case_idx
    par_dvhs = {
        o: (cohort.s_by_oar[o][med_parotid], cohort.v_by_oar[o][med_parotid]) for o in _OPENKBP_OARS
    }
    for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        tcp_v, pplus_v, feas_v, max_oar_v = [], [], [], []
        oar_means: dict[str, list[float]] = {}
        dysph_eqd2_v: list[float] = []
        for idx in range(len(cohort.case_ids)):
            cdvh = {o: (cohort.s_by_oar[o][idx], cohort.v_by_oar[o][idx]) for o in _OPENKBP_OARS}
            res = evaluate_config_cuda(cid, d_hn, t_hn, dr_hn, custom_dvhs=cdvh)
            tcp_v.append(float(res.tcp_eot[0].item()))
            pplus_v.append(float(res.p_plus_indep[0].item()))
            feas_v.append(bool(res.is_feasible[0].item()))
            ntcp_map = {o: float(nv[0].item()) for o, nv in res.ntcp_by_organ.items()}
            max_oar_v.append(max(ntcp_map.values()))
            for o, val in ntcp_map.items():
                oar_means.setdefault(o, []).append(val)
            if res.dysphagia_eqd2_ntcp is not None:
                dysph_eqd2_v.append(float(res.dysphagia_eqd2_ntcp[0].item()))

        n31_idx = [i for i, f in enumerate(feas_v) if f]
        n47_idx = [i for i, f in enumerate(feas_v) if not f]
        n31_sorted = sorted(n31_idx, key=lambda i: max_oar_v[i])
        bf_med_idx = n31_sorted[len(n31_sorted) // 2]
        bf_dvhs = {
            o: (cohort.s_by_oar[o][bf_med_idx], cohort.v_by_oar[o][bf_med_idx])
            for o in _OPENKBP_OARS
        }
        w_bf = solve_w95_5_window_cuda(cid, d_hn, g_hn, dr_hn, custom_dvhs=bf_dvhs)
        w_legacy = solve_w95_5_window_cuda(cid, d_hn, g_hn, dr_hn, custom_dvhs=par_dvhs)

        def _sub_stats(
            idxs: list[int],
            tv: list[float] = tcp_v,
            pv: list[float] = pplus_v,
            fv: list[bool] = feas_v,
            om: dict[str, list[float]] = oar_means,
        ) -> dict[str, Any]:
            n_s = len(idxs)
            return {
                "n_cases": n_s,
                "s_std_tcp_mean": round(sum(tv[i] for i in idxs) / n_s, 6),
                "s_std_p_plus_mean": round(sum(pv[i] for i in idxs) / n_s, 6),
                "s_std_feasible_count": sum(1 for i in idxs if fv[i]),
                "s_std_feasible_frac": round(sum(1 for i in idxs if fv[i]) / n_s, 4),
                "s_std_oar_mean_ntcp": {
                    o: round(sum(vs[i] for i in idxs) / n_s, 6) for o, vs in om.items()
                },
            }

        entry: dict[str, Any] = {
            "cohort": f"OpenKBP_N{len(cohort.case_ids)}",
            **_sub_stats(list(range(len(cohort.case_ids)))),
            "s_std_n31_feasible_subset": _sub_stats(n31_idx),
            "s_std_n47_infeasible_subset": _sub_stats(n47_idx),
            "w95_5_median_case": {
                "case_id": cohort.case_ids[bf_med_idx],
                "selection_basis": "median_max_oar_ntcp_within_n31_s_std_feasible",
                "attainable": w_bf.attainable,
                "w95_5_ratio": round(w_bf.w95_5_ratio, 4) if w_bf.w95_5_ratio else None,
                "zero_dose_ntcp": round(w_bf.zero_dose_ntcp, 6),
                "limiting_oar": w_bf.limiting_oar_at_ntcp05,
            },
            "legacy_parotid_median_pt139_infeasible_s_std": {
                "case_id": cohort.case_ids[med_parotid],
                "larynx_ntcp_s_std": round(oar_means["larynx"][med_parotid], 6),
                "attainable": w_legacy.attainable,
                "w95_5_ratio": round(w_legacy.w95_5_ratio, 4) if w_legacy.w95_5_ratio else None,
                "limiting_oar": w_legacy.limiting_oar_at_ntcp05,
            },
        }
        if dysph_eqd2_v:
            entry["s_std_dysphagia_eqd2_mean_extrapolative"] = round(
                sum(dysph_eqd2_v) / len(dysph_eqd2_v), 6
            )
        configs_summary[cid] = entry

    # 2A, 2B, 3, 4 across High/Moderate/Low_Sparing + Moderate_Sparing W_95/5.
    for cid in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"):
        site = CONFIG_SITE_MAP[cid]
        d_s, t_s, dr_s, g_s = _std_schedule(site, dev)
        strata_res: dict[str, Any] = {}
        for strat in _TIER_B_STRATA:
            r = evaluate_config_cuda(cid, d_s, t_s, dr_s, stratum=strat)
            strata_res[strat] = {
                "s_std_tcp": round(float(r.tcp_eot[0].item()), 6),
                "s_std_p_plus": round(float(r.p_plus_indep[0].item()), 6),
                "is_feasible": bool(r.is_feasible[0].item()),
                "cohort_status": r.cohort_status,
                "rejection_reason": r.rejection_reasons[0],
                "oar_ntcp": {o: round(float(v[0].item()), 6) for o, v in r.ntcp_by_organ.items()},
            }
        w_mod = solve_w95_5_window_cuda(cid, d_s, g_s, dr_s, stratum="Moderate_Sparing")
        configs_summary[cid] = {
            "strata": strata_res,
            "w95_5_moderate_sparing": {
                "attainable": w_mod.attainable,
                "status": w_mod.status,
                "zero_dose_ntcp": round(w_mod.zero_dose_ntcp, 6),
                "w95_5_ratio": round(w_mod.w95_5_ratio, 4) if w_mod.w95_5_ratio else None,
                "limiting_oar": w_mod.limiting_oar_at_ntcp05,
            },
        }

    return {"configs": configs_summary, "operating_points": operating_points}


def run_lens2_h2b_surface(csv_out_path: Path | None = None) -> dict[str, Any]:
    """Generate Lens 2 H2b 3x3 matrix, singularity check, and 108-row sensitivity CSV."""
    n10 = 10
    d_ref = torch.full((n10,), 2.0, dtype=torch.float64)
    dr10 = torch.full((n10,), 360.0, dtype=torch.float64)
    archetypes = {
        "front_loaded": torch.tensor(
            [1.9, 1.7, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1], dtype=torch.float64
        ),
        "back_loaded": torch.tensor(
            [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9], dtype=torch.float64
        ),
        "alternating_hi_lo": torch.tensor([1.6, 0.4] * 5, dtype=torch.float64),
    }
    dt_starts = (4.0, 6.0, 24.0)

    matrix_3x3: dict[str, dict[str, Any]] = {}
    for aname, w_vec in archetypes.items():
        matrix_3x3[aname] = {}
        for dt_s in dt_starts:
            t_vec = torch.arange(n10, dtype=torch.float64) * dt_s
            c = solve_h2b_projection_cuda(w_vec, d_ref, t_vec, dr10, t_half_t_h=1.0, t_half_o_h=3.5)
            matrix_3x3[aname][f"dt_{int(dt_s)}h"] = {
                "lambda_star": round(c.lambda_star, 8),
                "bed_residual_gy": c.bed_residual_gy,
                "delta_q_t_eff_gy2": round(c.delta_q_t_eff_gy2, 6),
                "delta_q_tilde_o_eff_gy2": round(c.delta_q_tilde_o_eff_gy2, 6),
                "rho_o_h2b_gy": round(c.rho_o_h2b_gy, 4) if math.isfinite(c.rho_o_h2b_gy) else None,
                "shift_pct": round(c.shift_pct, 2) if math.isfinite(c.shift_pct) else None,
                "flag": c.flag,
            }

    sing = verify_h2b_distinct_singularity_cuda()
    surf_rows: list[dict[str, Any]] = []
    for aname, w_vec in archetypes.items():
        for dt_s in dt_starts:
            t_vec = torch.arange(n10, dtype=torch.float64) * dt_s
            for t_t in (0.25, 1.0, 2.0):
                for t_o in (0.5, 2.0, 3.5, 6.0):
                    c = solve_h2b_projection_cuda(
                        w_vec, d_ref, t_vec, dr10, t_half_t_h=t_t, t_half_o_h=t_o
                    )
                    assert (
                        math.isfinite(c.rho_o_h2b_gy)
                        or c.flag == "SINGULAR_DENOMINATOR_NO_CROSSOVER"
                    )
                    rho_out: float | str = (
                        round(c.rho_o_h2b_gy, 4) if math.isfinite(c.rho_o_h2b_gy) else ""
                    )
                    surf_rows.append({
                        "archetype": aname, "dt_start_h": dt_s,
                        "T_half_T_h": t_t, "T_half_O_h": t_o,
                        "lambda_star": round(c.lambda_star, 8),
                        "bed_residual_Gy": f"{c.bed_residual_gy:.3e}",
                        "Delta_Q_T_eff_Gy2": round(c.delta_q_t_eff_gy2, 6),
                        "Delta_Q_tilde_O_eff_Gy2": round(c.delta_q_tilde_o_eff_gy2, 6),
                        "rho_O_h2b_Gy": rho_out,
                        "shift_pct": round(c.shift_pct, 2) if math.isfinite(c.shift_pct) else "",
                        "regime_flag": c.flag,
                    })

    out_csv = csv_out_path or (REPO_ROOT / "results" / "phase3" / "lens2_h2b_surface_108rows.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(surf_rows[0].keys()))
        writer.writeheader()
        writer.writerows(surf_rows)

    return {
        "matrix_3x3": matrix_3x3,
        "singularity_check": {
            "l2_distance_gy": round(sing.l2_distance_gy, 4),
            "delta_q_t_eff_gy2": sing.delta_q_t_eff_gy2,
            "delta_q_tilde_o_eff_gy2": round(sing.delta_q_tilde_o_eff_gy2, 4),
            "flag": sing.flag,
        },
        "surface_csv_path": str(out_csv),
        "surface_rows": len(surf_rows),
    }
