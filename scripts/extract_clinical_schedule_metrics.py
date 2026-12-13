"""Extract matched-cohort clinical schedule metrics & SF trajectories for Green Journal."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from rfie.config import REPO_ROOT
from rfie.physics.ntcp_cuda import load_ntcp_registry_specs, load_tier_b_dvhs
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP, evaluate_config_cuda
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda
from rfie.search.arm0_and_lens2 import OPENKBP_PRIMARY_PARQUET, load_openkbp_hnscc_cohort
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.search.tier2_init import ScheduleGenome, genome_from_lists, standard_clinical_genome

ALL_6: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)


def _pattern_label(d: np.ndarray, t_h: np.ndarray) -> str:
    n_fx = len(d)
    n_bid = int(np.sum(np.diff(t_h) < 23.9))
    n_gaps = int(np.sum(np.diff(t_h) >= 47.9))
    mid = max(1, n_fx // 2)
    early_m, late_m = float(d[:mid].mean()), float(d[mid:].mean())
    if float(np.std(d)) < 1e-6 and n_bid == 0:
        return "Standard uniform weekday fractionation"
    if n_fx <= 10 and n_bid == 0:
        trend = "escalating" if late_m > early_m + 0.3 else "modulated"
        return f"Spaced {trend} {n_fx}-fraction hypofractionation"
    if n_bid == 0 and n_gaps >= 2:
        return "Moderately hypofractionated weekday-only"
    if n_bid >= 10:
        trend = "gently escalating" if late_m > early_m + 0.1 else "modulated"
        return f"Accelerated {trend} hyperfractionated BID"
    return "Temporally modulated multi-fraction schedule"


def _load_locked_roles() -> dict[str, dict[str, ScheduleGenome]]:
    locked = json.loads(
        (REPO_ROOT / "results" / "phase4" / "phase4a_locked_setA_candidates.json").read_text(encoding="utf-8")  # noqa: E501
    )
    need: set[str] = set()
    role_ids: dict[str, dict[str, str]] = {}
    for cid in ALL_6:
        k = "2B_NSCLC_Huang_CRT__Moderate_Sparing" if cid == "2B_NSCLC_Huang_CRT" else cid
        h1b = str(locked[k]["h1b_champion_id"])
        cands = locked[k]["h1a_candidate_ids"]
        h1a = str(cands[1] if len(cands) > 1 else h1b)
        role_ids[cid] = {"h1b_champion": h1b, "best_h1a": h1a}
        need.update((h1b, h1a))

    by_sid: dict[str, ScheduleGenome] = {}
    for rel in (
        "results/phase3/tier1_pareto_seeds.parquet",
        "results/phase3/tier2_nsga3_pareto_fronts.parquet",
    ):
        tbl = pq.read_table(REPO_ROOT / rel, columns=["schedule_id", "payload_json"])
        for sid, pl_s in zip(
            tbl["schedule_id"].to_pylist(), tbl["payload_json"].to_pylist(), strict=True
        ):
            if sid in need and sid not in by_sid:
                pl = json.loads(str(pl_s))
                by_sid[sid] = genome_from_lists(pl["d"], pl["t"], pl["dr"])
    out: dict[str, dict[str, ScheduleGenome]] = {}
    for cid in ALL_6:
        out[cid] = {
            "S_std": standard_clinical_genome(cid),
            "best_h1a": by_sid[role_ids[cid]["best_h1a"]],
            "h1b_champion": by_sid[role_ids[cid]["h1b_champion"]],
        }
    return out


def _daily_sf_trajectory(
    g: ScheduleGenome, kin: Any, dev: torch.device
) -> list[dict[str, float]]:
    t_h = g.to_start_times()
    n_days = math.ceil(float(t_h[-1]) / 24.0) + 2
    traj: list[dict[str, float]] = []
    for day in range(n_days):
        sel = t_h <= (day * 24.0 + 1e-6)
        if not np.any(sel):
            traj.append({
                "day": float(day),
                "log10_s_viable": 0.0,
                "hypoxic_frac": round(float(kin.f_h0), 6),
            })
            continue
        d_sub = torch.tensor(g.doses[sel][None, :], dtype=torch.float64, device=dev)
        t_sub = torch.tensor(t_h[sel][None, :], dtype=torch.float64, device=dev)
        dr_sub = torch.tensor(g.dose_rates[sel][None, :], dtype=torch.float64, device=dev)
        res = simulate_tumor_ode_fused_cuda(d_sub, t_sub, dr_sub, kin)
        ns = max(float(res.n_surv.item()), 1e-300)
        nh = max(float(res.n_h.item()), 0.0)
        traj.append({
            "day": float(day),
            "log10_s_viable": round(math.log10(ns / kin.n0_default), 6),
            "hypoxic_frac": round(nh / ns, 6),
        })
    return traj


def extract_all_metrics() -> dict[str, Any]:
    """Compute matched-cohort BED, OAR EQD2/NTCP, and daily SF trajectories."""
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    kin_map = load_site_kinetics_dict()
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    roles = _load_locked_roles()

    tbl_kbp = pq.read_table(OPENKBP_PRIMARY_PARQUET, columns=["s_std_all_oars_feasible"])
    idx31 = [i for i, f in enumerate(tbl_kbp["s_std_all_oars_feasible"].to_pylist()) if bool(f)]
    coh = load_openkbp_hnscc_cohort(OPENKBP_PRIMARY_PARQUET, device=dev)
    dvhs_31 = {o: (coh.s_by_oar[o][idx31], coh.v_by_oar[o][idx31]) for o in coh.s_by_oar}
    d003_31: dict[str, torch.Tensor | float] = {
        o: coh.d003cc_s_by_oar[o][idx31] for o in coh.d003cc_s_by_oar
    }
    tb_m = load_tier_b_dvhs("Moderate_Sparing")

    out: dict[str, Any] = {"configs": {}}
    traj_sites = {"1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"}

    for cid in ALL_6:
        site_id = CONFIG_SITE_MAP[cid]
        kin = kin_map[site_id]
        cfg_entry: dict[str, Any] = {
            "site_id": site_id, "alpha_beta_tumor_gy": kin.rho_t_gy,
            "t_k_days": round(kin.t_k_h / 24.0, 2), "roles": {},
        }
        for role_name, g in roles[cid].items():
            t_h = g.to_start_times()
            d_t = torch.tensor(g.doses[None, :], dtype=torch.float64, device=dev)
            t_t = torch.tensor(t_h[None, :], dtype=torch.float64, device=dev)
            dr_t = torch.tensor(g.dose_rates[None, :], dtype=torch.float64, device=dev)
            res = evaluate_config_cuda(
                cid, d_t, t_t, dr_t,
                custom_dvhs=dvhs_31 if "HNSCC" in cid else None,
                d003cc_s=d003_31 if "HNSCC" in cid else None,
            )
            ott_h = float(t_h[-1] - t_h[0])
            bed_lq = float(np.sum(g.doses * (1.0 + g.doses / kin.rho_t_gy)))
            rep_pen = (math.log(2.0) / (kin.alpha_s * kin.t_eff_h)) * max(ott_h - kin.t_k_h, 0.0)

            d_tot = float(np.sum(g.doses))
            setb_p = REPO_ROOT / "results" / "phase4" / "phase4a_h1b_h1a_setB_results.json"
            setb_all = json.loads(setb_p.read_text(encoding="utf-8")) if setb_p.is_file() else {}
            k_sb = "2B_NSCLC_Huang_CRT__Moderate_Sparing" if cid == "2B_NSCLC_Huang_CRT" else cid
            dj_by_role = {
                str(it.get("role", "")): it
                for it in setb_all.get(k_sb, {}).get("h1a_individual_Dj", [])
            }

            oar_summary: dict[str, Any] = {}
            for oid, ntcp_t in res.ntcp_by_organ.items():
                sp = specs[(site_id, oid)]
                ntcp_mean = float(ntcp_t.mean().item())
                if sp.model_family == "LKB":
                    q_tot = float(
                        markov_lea_catcheside_cuda(
                            d_t, t_t, dr_t, sp.t_half_o_h, _validated=True
                        ).q_eff_total.item()
                    )
                    denom = 1.0 + 2.0 / sp.rho_o_gy
                    if "HNSCC" in cid:
                        s_mat, v_mat = dvhs_31[oid]
                        eqd2_k = (s_mat * d_tot + (s_mat ** 2) * (q_tot / sp.rho_o_gy)) / denom
                        eqd2_val = float(
                            eqd2_k.max(dim=1).values.mean().item()
                            if oid in ("spinal_cord", "brainstem")
                            else (v_mat * eqd2_k).sum(dim=1).mean().item()
                        )
                    else:
                        tb_k = dict(_TIER_B_MAP[cid])[oid]
                        s_np = np.asarray(tb_m[tb_k]["s_Ok"], dtype=np.float64)
                        v_np = np.asarray(tb_m[tb_k]["v_Ok"], dtype=np.float64)
                        eqd2_np = (s_np * d_tot + (s_np ** 2) * (q_tot / sp.rho_o_gy)) / denom
                        eqd2_val = float(
                            np.max(eqd2_np)
                            if oid in ("spinal_cord", "brainstem", "optic_pathway")
                            else np.sum(v_np * eqd2_np)
                        )
                    oar_summary[oid] = {
                        "ntcp_pct": round(100.0 * ntcp_mean, 2),
                        "eqd2_gy": round(eqd2_val, 2),
                        "dose_metric_type": "PER_BIN_EQD2_GY",
                        "tau_pct": round(100.0 * sp.tau, 1),
                    }
                else:
                    tb_k = "HNSCC_HYBRID_swallowing_spcm" if oid == "swallowing_spcm_sgl" else dict(_TIER_B_MAP[cid])[oid]  # noqa: E501
                    s_arr = np.asarray(tb_m[tb_k]["s_Ok"], dtype=np.float64)
                    v_arr = np.asarray(tb_m[tb_k]["v_Ok"], dtype=np.float64)
                    mean_phys = float(np.sum(v_arr * s_arr) * d_tot)
                    oar_summary[oid] = {
                        "ntcp_pct": round(100.0 * ntcp_mean, 2),
                        "eqd2_gy": None,
                        "mean_physical_dose_gy": round(mean_phys, 2),
                        "dose_metric_type": "MEAN_PHYSICAL_DOSE_GY_NOT_EQD2",
                        "tau_pct": round(100.0 * sp.tau, 1),
                    }

            sb_role = dj_by_role.get(role_name, {})
            mid = max(1, len(g.doses) // 2)
            cfg_entry["roles"][role_name] = {
                "n_fx": len(g.doses),
                "total_dose_gy": round(float(np.sum(g.doses)), 2),
                "dose_min_gy": round(float(np.min(g.doses)), 2),
                "dose_max_gy": round(float(np.max(g.doses)), 2),
                "ott_days": round(ott_h / 24.0 + 1.0, 1),
                "n_bid_pairs": int(np.sum(np.diff(t_h) < 23.9)),
                "n_gaps_ge_48h": int(np.sum(np.diff(t_h) >= 47.9)),
                "early_mean_gy": round(float(np.mean(g.doses[:mid])), 2),
                "late_mean_gy": round(float(np.mean(g.doses[mid:])), 2),
                "pattern_label": _pattern_label(g.doses, t_h),
                "bed_lq_gy": round(bed_lq, 2),
                "bed_time_adj_gy": round(bed_lq - rep_pen, 2),
                "tcp_eot": round(float(res.tcp_eot.item()), 4),
                "e_setB_tcp": sb_role.get("e_setB_tcp"),
                "e_setB_p_plus": sb_role.get("e_setB_p_plus"),
                "e_setB_delta_p_plus": sb_role.get("e_setB_delta_p_plus"),
                "p_setB_Dj": sb_role.get("p_setB_Dj"),
                "max_oar_ntcp_pct": round(max(v["ntcp_pct"] for v in oar_summary.values()), 2),
                "oars": oar_summary,
                "days": [round(float(x / 24.0), 2) for x in t_h],
                "doses_gy": [round(float(x), 4) for x in g.doses],
                "sf_trajectory": _daily_sf_trajectory(g, kin, dev) if cid in traj_sites else [],
            }
        out["configs"][cid] = cfg_entry

    out_p = REPO_ROOT / "manuscript" / "green_journal" / "clinical_schedule_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} ({out_p.stat().st_size} bytes)")
    return out


if __name__ == "__main__":
    extract_all_metrics()
