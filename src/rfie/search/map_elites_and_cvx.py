"""800-cell MAP-Elites archive & fixed-timing complete-repair LQ convex benchmark."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import scipy
import scipy.optimize
import torch

from rfie.ledger.schedule_vault import ScheduleRecord, ScheduleVault
from rfie.physics import (
    CONFIG_SITE_MAP,
    evaluate_config_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    load_tier_b_dvhs,
)
from rfie.search.arm0_and_lens2 import (
    _OPENKBP_OARS,
    OpenKbpHnsccCohort,
    compute_s_std_n31_n47_indices,
)
from rfie.search.tier2_eval import _TIER_B_MAP, ConfigGpuContext, evaluate_batch_for_config
from rfie.search.tier2_init import (
    DOSE_RATES_GY_H,
    ScheduleGenome,
    genome_from_lists,
    pack_genomes_padded,
    project_genome,
    standard_clinical_genome,
)

_SITE_NFX: dict[str, int] = {
    "1A_HNSCC_Pure": 35, "1B_HNSCC_Hybrid": 35, "2A_NSCLC_Belderbos_RT": 30,
    "2B_NSCLC_Huang_CRT": 30, "3_PROSTATE": 39, "4_GBM": 30,
}


def compute_behavioral_cell(
    doses: np.ndarray, t_starts_h: np.ndarray, dose_rates: np.ndarray
) -> tuple[int, int, int]:
    """Map schedule to 10x10x8 cell: (Dose Gini, Front-Loading Index, Max Gap w/ >196h Bin 8)."""
    d = np.asarray(doses, dtype=np.float64)
    n = d.size
    d_sum = float(np.sum(d))
    if n <= 1 or d_sum <= 0.0:
        gini = 0.0
    else:
        d_sorted = np.sort(d)
        idx = np.arange(1, n + 1, dtype=np.float64)
        gini = float(np.sum((2.0 * idx - n - 1.0) * d_sorted) / (n * d_sum))
    gini_bin = int(np.clip(int(np.floor(np.clip(gini, 0.0, 0.999999) * 10.0)), 0, 9))

    taus = d / np.asarray(dose_rates, dtype=np.float64)
    t_end = float(t_starts_h[-1] + taus[-1])
    t_mid = float(t_starts_h[0]) + 0.5 * (t_end - float(t_starts_h[0]))
    front_frac = float(np.sum(d[t_starts_h <= t_mid + 1e-9]) / max(d_sum, 1e-12))
    front_bin = int(np.clip(int(np.floor(np.clip(front_frac, 0.0, 0.999999) * 10.0)), 0, 9))

    if n <= 1:
        max_gap = 4.0
    else:
        gaps = t_starts_h[1:] - (t_starts_h[:-1] + taus[:-1])
        max_gap = float(np.max(gaps))
    if max_gap > 196.0:
        gap_bin = 7
    else:
        # 7 uniform bins across [4.0, 196.0] h (width 27.428571 h).
        g_norm = np.clip((max_gap - 4.0) / 192.0, 0.0, 0.999999)
        gap_bin = int(np.clip(int(np.floor(g_norm * 7.0)), 0, 6))
    return (gini_bin, front_bin, gap_bin)


def _rank_key(rec: dict[str, Any]) -> tuple[int, float, float, float, float]:
    return (
        1 if bool(rec["is_feasible"]) else 0,
        float(rec["p_plus_indep"]),
        -float(rec["log10_n_surv"]),
        -float(rec["max_oar_ntcp"]),
        -float(rec["ott_days"]),
    )


def is_better_archive_entry(cand: dict[str, Any], cur: dict[str, Any]) -> bool:
    """Order-invariant tie-breaker: maximize _rank_key, break exact ties by min schedule_id."""
    kc, kr = _rank_key(cand), _rank_key(cur)
    if kc != kr:
        return kc > kr
    return str(cand["schedule_id"]) < str(cur["schedule_id"])


def _mutate_genome(g: ScheduleGenome, domain: str, rng: np.random.Generator) -> ScheduleGenome:
    d = g.doses.copy()
    gaps = g.gaps_h.copy()
    dr = g.dose_rates.copy()
    n = d.size
    mask = rng.random(n) < 0.35
    if not np.any(mask):
        mask[int(rng.integers(0, n))] = True
    d[mask] += rng.normal(0.0, 1.0 if domain == "primary_le_8Gy" else 2.0, size=int(mask.sum()))
    if gaps.size > 0 and rng.random() < 0.5:
        gm = rng.random(gaps.size) < 0.35
        gaps[gm] += rng.normal(0.0, 24.0, size=int(gm.sum()))
    if rng.random() < 0.2:
        dr[int(rng.integers(0, n))] = float(rng.choice(DOSE_RATES_GY_H))
    if rng.random() < 0.2:
        new_n = int(np.clip(n + int(rng.choice([-2, -1, 1, 2])), 3, 45))
        if new_n > n:
            d = np.concatenate([d, rng.uniform(1.0, 4.0, size=new_n - n)])
            gaps = np.concatenate([gaps, np.full(new_n - n, 24.0)])
            dr = np.concatenate([dr, np.full(new_n - n, float(dr[-1]))])
        elif new_n < n:
            d, gaps, dr = d[:new_n], gaps[: new_n - 1], dr[:new_n]
    return project_genome(d, gaps, dr, domain)


def run_map_elites_config_domain(
    ctx: ConfigGpuContext,
    domain: str,
    seeds_rows: list[dict[str, Any]],
    nsga3_elites: list[dict[str, Any]],
    *,
    config_index: int = 0,
    batch_size: int = 4000,
    n_batches: int = 50,
    vault: ScheduleVault | None = None,
) -> dict[str, Any]:
    """Run deterministic 800-cell MAP-Elites for one (config_id, domain) pair."""
    t0 = time.perf_counter()
    archive: dict[tuple[int, int, int], dict[str, Any]] = {}

    def _insert(entry: dict[str, Any]) -> None:
        g: ScheduleGenome = entry["genome"]
        cell = compute_behavioral_cell(g.doses, g.to_start_times(), g.dose_rates)
        cur = archive.get(cell)
        if cur is None or is_better_archive_entry(entry, cur):
            archive[cell] = entry

    imported: list[tuple[str, ScheduleGenome]] = []
    t1_filtered = sorted(
        (r for r in seeds_rows if r["site_config"] == ctx.config_id and r["domain"] == domain),
        key=lambda r: str(r["schedule_id"]),
    )
    for r in t1_filtered:
        imported.append((str(r["schedule_id"]), genome_from_lists(r["d"], r["t"], r["dr"])))
    for e in sorted(nsga3_elites, key=lambda x: str(x["schedule_id"])):
        imported.append((str(e["schedule_id"]), e["genome"]))

    rejected_infeasible_seeds = 0
    if imported:
        imp_genomes = [g for _, g in imported]
        dp_i, tp_i, drp_i, mp_i = pack_genomes_padded(imp_genomes)
        ev_imp = evaluate_batch_for_config(ctx, dp_i, tp_i, drp_i, mp_i)
        for i, (sid, g) in enumerate(imported):
            if not bool(ev_imp["is_feasible"][i]):
                rejected_infeasible_seeds += 1
                continue
            _insert({
                "schedule_id": sid, "genome": g, "is_feasible": True,
                "p_plus_indep": float(ev_imp["p_plus_indep"][i]),
                "log10_n_surv": float(ev_imp["log10_n_surv"][i]),
                "max_oar_ntcp": float(ev_imp["max_oar_ntcp"][i]),
                "ott_days": float(ev_imp["ott_days"][i]),
                "tcp_eot": float(ev_imp["tcp_eot"][i]),
            })

    # Stage 2: GPU-batched MAP-Elites search.
    rng = np.random.default_rng(2026 + config_index + (0 if domain == "primary_le_8Gy" else 100))
    for _ in range(n_batches):
        occ = [archive[k]["genome"] for k in sorted(archive)]
        if not occ:
            occ = [standard_clinical_genome(ctx.config_id)]
        parents = [occ[int(rng.integers(0, len(occ)))] for _ in range(batch_size)]
        cands = [_mutate_genome(p, domain, rng) for p in parents]
        dp, tp, drp, mp = pack_genomes_padded(cands)
        ev = evaluate_batch_for_config(ctx, dp, tp, drp, mp)
        for i, g in enumerate(cands):
            _insert({
                "schedule_id": g.schedule_id(), "genome": g,
                "is_feasible": bool(ev["is_feasible"][i]),
                "p_plus_indep": float(ev["p_plus_indep"][i]),
                "log10_n_surv": float(ev["log10_n_surv"][i]),
                "max_oar_ntcp": float(ev["max_oar_ntcp"][i]),
                "ott_days": float(ev["ott_days"][i]),
                "tcp_eot": float(ev["tcp_eot"][i]),
            })

    if vault is not None:
        for cell_k in sorted(archive):
            e = archive[cell_k]
            g = e["genome"]
            pl = {
                "d": [round(float(x), 6) for x in g.doses],
                "t": [round(float(x), 6) for x in g.to_start_times()],
                "dr": [round(float(x), 4) for x in g.dose_rates],
                "log10_n_surv": round(float(e["log10_n_surv"]), 6), "cell": list(cell_k),
            }
            vault.append(ScheduleRecord(
                schedule_id=str(e["schedule_id"]), site_config=ctx.config_id,
                lens="tier2_map_elites", domain=domain, n_active=g.n_active,
                ott_days=float(e["ott_days"]), max_dose_gy=float(np.max(g.doses)),
                is_feasible=bool(e["is_feasible"]),
                rejection_reason="" if e["is_feasible"] else "CAP_EXCEEDED",
                tcp_eot=float(e["tcp_eot"]), p_plus_indep=float(e["p_plus_indep"]),
                max_oar_ntcp=float(e["max_oar_ntcp"]),
                payload_json=json.dumps(pl, separators=(",", ":"), sort_keys=True),
            ))

    feas_entries = [e for e in archive.values() if e["is_feasible"]]
    champ = (
        max(feas_entries, key=lambda r: (r["p_plus_indep"], -r["log10_n_surv"], r["schedule_id"]))
        if feas_entries else None
    )
    return {
        "config_id": ctx.config_id, "domain": domain,
        "occupied_cells": len(archive), "feasible_cells": len(feas_entries),
        "rejected_infeasible_seeds": rejected_infeasible_seeds,
        "coverage_pct": round(100.0 * len(archive) / 800.0, 2),
        "total_search_evals": batch_size * n_batches,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "top_champion": (
            {k: v for k, v in champ.items() if k != "genome"} if champ else None
        ),
    }


def _kkt_residual_box_sum(d: np.ndarray, grad: np.ndarray, lo: float, hi: float) -> float:
    interior = (d > lo + 1e-6) & (d < hi - 1e-6)
    nu = float(np.median(grad[interior])) if np.any(interior) else float(np.median(grad))
    res = np.where(
        interior,
        np.abs(grad - nu),
        np.where(d <= lo + 1e-6, np.maximum(0.0, nu - grad), np.maximum(0.0, grad - nu)),
    )
    return float(np.max(res))


def run_convex_benchmark_all_configs(
    cohort: OpenKbpHnsccCohort | None,
    *,
    device: torch.device | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Provably convex OAR-BED minimization QP (fixed n_std, sum d >= D_std, [0.5, 8.0] Gy)."""
    dev = torch.device("cpu") if device is None or device.type == "cuda" else device
    solver_name = f"scipy.optimize.SLSQP=={scipy.__version__}"
    kin_dict = load_site_kinetics_dict()
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    tb_mod = load_tier_b_dvhs("Moderate_Sparing")
    idx31 = compute_s_std_n31_n47_indices(cohort, specs, dev)[0].tolist() if cohort is not None else []  # noqa: E501
    out: dict[str, Any] = {
        "solver": solver_name,
        "benchmark_scope": "RESTRICTED_FIXED_N_FIXED_TOTAL_DOSE_CONVEX_OAR_BED_QP_EQUAL_DOSE_SANITY_CHECK_NOT_GLOBAL_OPTIMUM",  # noqa: E501
        "configs": {},
    }
    for cid, n_fx in _SITE_NFX.items():
        site_id, g_std = CONFIG_SITE_MAP[cid], standard_clinical_genome(cid)
        rho_t, d0 = float(kin_dict[CONFIG_SITE_MAP[cid]].rho_t_gy), g_std.doses.copy()
        d_std_tot = float(np.sum(d0))
        t_t = torch.tensor(g_std.to_start_times()[None, :], dtype=torch.float64, device=dev)
        dr_t = torch.tensor(g_std.dose_rates[None, :], dtype=torch.float64, device=dev)
        m_t = torch.ones((1, n_fx), dtype=torch.bool, device=dev)
        custom_dvhs = None
        oar_dvhs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
            if cohort is not None:
                med31 = idx31[len(idx31) // 2]
                custom_dvhs = {o: (cohort.s_by_oar[o][med31].to(dev), cohort.v_by_oar[o][med31].to(dev)) for o in _OPENKBP_OARS}  # noqa: E501
                oar_dvhs.update(custom_dvhs)
        else:
            for oid, tb_k in _TIER_B_MAP[cid]:
                oar_dvhs[oid] = (torch.tensor(tb_mod[tb_k]["s_Ok"], dtype=torch.float64, device=dev), torch.tensor(tb_mod[tb_k]["v_Ok"], dtype=torch.float64, device=dev))  # noqa: E501

        c_lin, q_quad = 0.0, 0.0
        for oid, (s_o, v_o) in oar_dvhs.items():
            sp = specs.get((site_id, oid))
            tau_o = sp.tau if sp is not None else 0.25
            rho_o = sp.rho_o_gy if sp is not None else 3.0
            s_mean = float(torch.sum(v_o * s_o).item())
            s_sq_mean = float(torch.sum(v_o * (s_o ** 2)).item())
            w_o = 1.0 / max(tau_o, 1e-4)
            c_lin += w_o * s_mean
            q_quad += w_o * s_sq_mean / max(rho_o, 0.1)
        if q_quad <= 0.0:
            c_lin, q_quad = 1.0, 0.1

        min_eig = 2.0 * q_quad
        opt = scipy.optimize.minimize(
            lambda x, _c=c_lin, _q=q_quad: float(_c * np.sum(x) + _q * np.sum(x ** 2)),
            np.minimum(d0 * 1.05, 8.0),
            jac=lambda x, _c=c_lin, _q=q_quad: _c + 2.0 * _q * x,
            method="SLSQP",
            bounds=[(0.5, 8.0)] * n_fx,
            constraints={
                "type": "ineq",
                "fun": lambda x, _dt=d_std_tot: float(np.sum(x) - _dt),
                "jac": lambda x: np.ones_like(x),
            },
            options={"maxiter": 50 if smoke else 200, "ftol": 1e-8},
        )
        d_raw = np.asarray(opt.x, dtype=np.float64)
        primal_viol = max(
            0.0, d_std_tot - float(np.sum(d_raw)),
            float(np.max(0.5 - d_raw)), float(np.max(d_raw - 8.0)),
        )
        kkt_res = _kkt_residual_box_sum(d_raw, c_lin + 2.0 * q_quad * d_raw, 0.5, 8.0)
        d_sol = np.round(np.clip(d_raw, 0.5, 8.0) * 4.0) / 4.0
        post_primal = max(0.0, d_std_tot - float(np.sum(d_sol)), float(np.max(0.5 - d_sol)), float(np.max(d_sol - 8.0)))  # noqa: E501
        post_kkt = _kkt_residual_box_sum(d_sol, c_lin + 2.0 * q_quad * d_sol, 0.5, 8.0)
        d_sol_t = torch.tensor(d_sol[None, :], dtype=torch.float64, device=dev)
        res_sol = evaluate_config_cuda(
            cid, d_sol_t, t_t, dr_t, mask=m_t, custom_dvhs=custom_dvhs,
            allow_synthetic_hnscc_smoke=True, build_reason_strings=False,
        )
        clin_feas = bool(res_sol.is_feasible[0])
        verified = bool(opt.success) and (min_eig > 0.0) and (primal_viol <= 1e-6) and (kkt_res <= 1e-5) and (post_primal <= 1e-6) and (post_kkt <= 1e-6) and clin_feas  # noqa: E501
        tcp_v = float(res_sol.tcp_eot[0])
        log10_v = math.log10(max(-math.log(max(tcp_v, 1e-300)), 1e-300)) if tcp_v > 0.0 else 6.0
        tum_bed = round(float(np.sum(d_sol + (d_sol ** 2) / rho_t)), 4)
        out["configs"][cid] = {
            "n_fx": n_fx, "status": "VERIFIED_CONVEX_QP_FEASIBLE" if verified else "INFEASIBLE_OR_UNCONVERGED",  # noqa: E501
            "included_in_reference_optima": verified, "solver_success": bool(opt.success),
            "hessian_min_eig": round(min_eig, 8), "primal_violation": round(primal_viol, 10),
            "kkt_residual": round(kkt_res, 10),
            "post_round_primal_violation": round(post_primal, 10),
            "post_round_kkt_residual": round(post_kkt, 10),
            "post_round_dose_sum_gy": round(float(np.sum(d_sol)), 4),
            "post_round_oar_feasible": clin_feas,
            "convex_total_dose_gy": round(float(np.sum(d_sol)), 4) if verified else None,
            "convex_oar_bed_obj_gy": round(float(c_lin * np.sum(d_sol) + q_quad * np.sum(d_sol ** 2)), 4),  # noqa: E501
            "convex_tumor_bed_gy": tum_bed, "convex_lq_bed_gy": tum_bed,
            "is_feasible": clin_feas, "tcp_eot": round(tcp_v, 6), "log10_n_surv": round(log10_v, 6),
            "p_plus_indep": round(float(res_sol.p_plus_indep[0]), 6),
            "max_oar_ntcp": round(float(max(float(v[0]) for v in res_sol.ntcp_by_organ.values())), 6),  # noqa: E501
        }
    return out
