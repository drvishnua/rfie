"""Lens 3 Dynamic Iso-TCP Evaluation holding dose rates and end-to-start gaps fixed."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import optimize

from rfie.physics import (
    CONFIG_SITE_MAP,
    evaluate_config_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    solve_dual_n0_operating_points,
)
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort, compute_s_std_n31_n47_indices
from rfie.search.tier2_init import ScheduleGenome, project_genome, standard_clinical_genome


def _scale_genome_fixed_gaps(g: ScheduleGenome, lam: float) -> ScheduleGenome:
    d = g.doses * lam
    return ScheduleGenome(doses=d, gaps_h=g.gaps_h, dose_rates=g.dose_rates)


def _eval_tcp_and_log10n(
    site_id: str,
    g: ScheduleGenome,
    dev: torch.device,
    *,
    n0_override: float | None = None,
) -> tuple[float, float]:
    kin = load_site_kinetics_dict()[site_id]
    d_t = torch.tensor(g.doses[None, :], dtype=torch.float64, device=dev)
    t_t = torch.tensor(g.to_start_times()[None, :], dtype=torch.float64, device=dev)
    dr_t = torch.tensor(g.dose_rates[None, :], dtype=torch.float64, device=dev)
    m_t = torch.ones_like(d_t, dtype=torch.bool)
    res = simulate_tumor_ode_fused_cuda(
        d_t, t_t, dr_t, kin, mask=m_t, dt_sub=0.25, n0_override=n0_override
    )
    tcp = float(res.tcp_eot[0])
    log10n = float(torch.log10(torch.clamp(res.n_surv[0], min=1e-300)))
    return tcp, log10n


def solve_dynamic_isotcp_schedule(
    config_id: str,
    archetype: str,
    g_cand: ScheduleGenome,
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    device: torch.device | None = None,
    n0_override: float | None = None,
    operating_point_label: str = "nominal",
) -> dict[str, Any]:
    """Scale g_cand doses (holding D_dot_i & gaps fixed) to match S_std TCP_EoT or log10_n_surv."""
    dev = device or torch.device("cpu")
    site_id = CONFIG_SITE_MAP[config_id]
    g_std = standard_clinical_genome(config_id)
    tcp_std, log10n_std = _eval_tcp_and_log10n(site_id, g_std, dev, n0_override=n0_override)

    match_mode = "tcp_eot" if tcp_std >= 1e-4 else "log10_n_surv"
    estimand_regime = (
        "ISO_TCP_EOT" if tcp_std >= 1e-4 else "ISO_SURVIVOR_BURDEN_LOG10_NSURV"
    )
    n_surv_std = math.pow(10.0, log10n_std) if log10n_std < 300.0 else 1e300
    log10_tcp_std = -n_surv_std / math.log(10.0)

    def _f(lam: float) -> float:
        tcp_l, log10n_l = _eval_tcp_and_log10n(
            site_id, _scale_genome_fixed_gaps(g_cand, lam), dev, n0_override=n0_override
        )
        return (tcp_l - tcp_std) if match_mode == "tcp_eot" else (log10n_std - log10n_l)

    # Single batched B=64 GPU coarse-grid evaluation to tightly bracket lambda* before brentq.
    b_dev = torch.device("cuda:0") if torch.cuda.is_available() else dev
    kin = load_site_kinetics_dict()[site_id]
    lams = np.linspace(0.05, 5.0, 64, dtype=np.float64)
    d_grid = torch.tensor(
        lams[:, None] * g_cand.doses[None, :], dtype=torch.float64, device=b_dev
    )
    t_grid = torch.tensor(
        np.stack([
            _scale_genome_fixed_gaps(g_cand, float(lam)).to_start_times() for lam in lams
        ]),
        dtype=torch.float64, device=b_dev,
    )
    dr_grid = torch.tensor(
        np.repeat(g_cand.dose_rates[None, :], 64, axis=0), dtype=torch.float64, device=b_dev
    )
    m_grid = torch.ones_like(d_grid, dtype=torch.bool)
    res_grid = simulate_tumor_ode_fused_cuda(
        d_grid, t_grid, dr_grid, kin, mask=m_grid, dt_sub=0.25, n0_override=n0_override
    )
    if match_mode == "tcp_eot":
        f_grid = res_grid.tcp_eot.cpu().numpy() - tcp_std
    else:
        f_grid = log10n_std - torch.log10(torch.clamp(res_grid.n_surv, min=1e-300)).cpu().numpy()

    idx_pos = np.flatnonzero(f_grid >= 0.0)
    if idx_pos.size > 0 and int(idx_pos[0]) > 0:
        k = int(idx_pos[0])
        lo, hi = float(lams[k - 1]), float(lams[k])
    else:
        lo, hi = 0.05, 5.0
        f_lo, f_hi = _f(lo), _f(hi)
        while f_lo > 0.0 and lo > 1e-4:
            lo *= 0.5
            f_lo = _f(lo)
        while f_hi < 0.0 and hi < 20.0:
            hi *= 1.5
            f_hi = _f(hi)
    lam_star = float(optimize.brentq(_f, lo, hi, xtol=1e-4, rtol=1e-4, maxiter=15))
    g_iso = _scale_genome_fixed_gaps(g_cand, lam_star)
    tcp_iso, log10n_iso = _eval_tcp_and_log10n(site_id, g_iso, dev, n0_override=n0_override)

    custom_dvhs = None
    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid") and cohort is not None:
        specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
        idx31, _ = compute_s_std_n31_n47_indices(cohort, specs, dev)
        med31 = int(idx31[len(idx31) // 2])
        custom_dvhs = {
            o: (cohort.s_by_oar[o][med31].to(dev), cohort.v_by_oar[o][med31].to(dev))
            for o in ("spinal_cord", "brainstem", "parotid_contralateral", "larynx")
        }
    d_t = torch.tensor(g_iso.doses[None, :], dtype=torch.float64, device=dev)
    t_t = torch.tensor(g_iso.to_start_times()[None, :], dtype=torch.float64, device=dev)
    dr_t = torch.tensor(g_iso.dose_rates[None, :], dtype=torch.float64, device=dev)
    m_t = torch.ones_like(d_t, dtype=torch.bool)
    ev = evaluate_config_cuda(
        config_id, d_t, t_t, dr_t, mask=m_t, custom_dvhs=custom_dvhs,
        allow_synthetic_hnscc_smoke=True, build_reason_strings=False,
    )
    max_ntcp = float(max(float(v[0]) for v in ev.ntcp_by_organ.values()))
    p_plus_iso = float(tcp_iso * math.prod(1.0 - float(v[0]) for v in ev.ntcp_by_organ.values()))
    d_iso = g_iso.doses
    t_iso = g_iso.to_start_times()
    taus_iso = d_iso / np.maximum(g_iso.dose_rates, 1e-6)
    gaps_iso = (
        t_iso[1:] - (t_iso[:-1] + taus_iso[:-1]) if d_iso.size > 1
        else np.array([24.0], dtype=np.float64)
    )
    has_overlap = bool(np.any(gaps_iso < -1e-9))
    min_gap_h = float(np.min(gaps_iso))
    ott_days = float((t_iso[-1] + taus_iso[-1] - t_iso[0]) / 24.0)
    min_d = float(np.min(d_iso))
    max_d = float(np.max(d_iso))
    oar_feas = bool(ev.is_feasible[0])
    sched_feas = bool(
        min_d >= 0.50 - 1e-9 and max_d <= 8.00 + 1e-9
        and ott_days <= 56.0 + 1e-9 and min_gap_h >= 4.0 - 1e-9 and not has_overlap
    )
    return {
        "config_id": config_id,
        "operating_point": operating_point_label,
        "archetype": archetype,
        "match_mode": match_mode,
        "estimand_regime": estimand_regime,
        "uncertainty_regime": "NOMINAL_FIXED_MLE_EXPLORATORY_SEARCH_NOT_POSTERIOR_VALIDATED",
        "lambda_star": round(lam_star, 6),
        "total_dose_gy": round(float(np.sum(d_iso)), 4),
        "min_dose_gy": round(min_d, 4),
        "max_dose_gy": round(max_d, 4),
        "ott_days": round(ott_days, 4),
        "min_gap_h": round(min_gap_h, 4),
        "has_beam_overlap": has_overlap,
        "tcp_std": round(tcp_std, 6),
        "log10_tcp_std": round(log10_tcp_std, 6),
        "tcp_iso": round(tcp_iso, 6),
        "delta_tcp_eot": round(tcp_iso - tcp_std, 6),
        "log10_n_surv_std": round(log10n_std, 6),
        "log10_n_surv_iso": round(log10n_iso, 6),
        "delta_log10_n_surv": round(log10n_iso - log10n_std, 6),
        "p_plus_indep_iso": round(p_plus_iso, 6),
        "max_oar_ntcp_iso": round(max_ntcp, 6),
        "oar_feasible": oar_feas,
        "schedule_feasible": sched_feas,
        "is_feasible": bool(oar_feas and sched_feas),
    }


def _archetype_schedules(config_id: str) -> dict[str, ScheduleGenome]:
    g_std = standard_clinical_genome(config_id)
    n = g_std.n_active
    d_mean = float(np.mean(g_std.doses))
    return {
        "front_loaded": project_genome(
            np.linspace(d_mean * 1.5, d_mean * 0.5, n),
            g_std.gaps_h, g_std.dose_rates, "primary_le_8Gy",
        ),
        "back_loaded": project_genome(
            np.linspace(d_mean * 0.5, d_mean * 1.5, n),
            g_std.gaps_h, g_std.dose_rates, "primary_le_8Gy",
        ),
        "alternating_hi_lo": project_genome(
            np.array([d_mean * 1.5 if i % 2 == 0 else d_mean * 0.5 for i in range(n)]),
            g_std.gaps_h, g_std.dose_rates, "primary_le_8Gy",
        ),
        "weekend_extended": project_genome(
            g_std.doses,
            np.array([96.0 if (i + 1) % 5 == 0 else 24.0 for i in range(n - 1)]),
            g_std.dose_rates, "primary_le_8Gy",
        ),
    }


def run_lens3_isotcp_suite(
    champions_by_config: dict[str, ScheduleGenome] | None = None,
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    device: torch.device | None = None,
    configs: tuple[str, ...] | None = None,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    """Run Lens 3 Dynamic Iso-TCP across configs (nominal + Arm A/B operating points)."""
    dev = torch.device("cpu") if device is None or device.type == "cuda" else device
    kin_dict = load_site_kinetics_dict()
    rows: list[dict[str, Any]] = []
    cfg_list = configs or (
        "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
        "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
    )
    for cid in cfg_list:
        site_id = CONFIG_SITE_MAP[cid]
        g_std = standard_clinical_genome(cid)
        op_pts: list[tuple[str, float | None]] = [("nominal", None)]
        if not smoke:
            if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
                       "2B_NSCLC_Huang_CRT", "3_PROSTATE"):
                dual = solve_dual_n0_operating_points(
                    site_id,
                    torch.tensor(g_std.doses, dtype=torch.float64, device=dev),
                    torch.tensor(g_std.to_start_times(), dtype=torch.float64, device=dev),
                    torch.tensor(g_std.dose_rates, dtype=torch.float64, device=dev),
                    kinetics=kin_dict[site_id],
                )
                p50 = next(a for a in dual if a.label == "p_base=0.50")
                op_pts.append(("arm_a_pbase_0.50", float(p50.n0_values.reshape(-1)[0])))
            else:
                op_pts.append(("arm_b_n0_1e5", 1e5))

        archs = _archetype_schedules(cid)
        if smoke:
            archs = {"front_loaded": archs["front_loaded"]}
        elif champions_by_config and cid in champions_by_config:
            archs["tier2_champion"] = champions_by_config[cid]
        for op_lbl, n0_val in op_pts:
            for a_name, g_cand in archs.items():
                rows.append(solve_dynamic_isotcp_schedule(
                    cid, a_name, g_cand, cohort=cohort, device=dev,
                    n0_override=n0_val, operating_point_label=op_lbl,
                ))
    return rows
