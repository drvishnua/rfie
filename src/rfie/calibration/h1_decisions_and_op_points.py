"""Set A locking, single-shot Set B H1b/H1a decisions, & 6 operating-point scenarios."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rfie.calibration.bayesian_models import compute_binary_mcse
from rfie.calibration.posterior_eval_cuda import (
    CandidateSchedule,
    evaluate_candidates_posterior_cuda,
)
from rfie.physics.ntcp_cuda import load_ntcp_registry_specs
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.tumor_ode_cuda import BatchedSiteKinetics, load_site_kinetics_dict
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.search.tier2_init import standard_clinical_genome


def _h1_indicators(
    cand_idx: int,
    mat: Any,
    std_idx: int,
    tau_by_oar: dict[str, float],
    *,
    non_worsen_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-draw binary H1b and H1a dominance indicators for one candidate."""
    ott_ok = float(mat.ott_days[cand_idx]) <= float(mat.ott_days[std_idx]) + non_worsen_tol
    oar_ok = bool(mat.is_feasible[cand_idx])
    strict_improve_oar = False
    for oid, tau_o in tau_by_oar.items():
        c_val = float(mat.oar_ntcps[oid][cand_idx])
        s_val = float(mat.oar_ntcps[oid][std_idx])
        if c_val > min(tau_o, s_val + non_worsen_tol):
            oar_ok = False
        if c_val < s_val - 0.005:
            strict_improve_oar = True

    if not (ott_ok and oar_ok):
        z = np.zeros(mat.tcp_eot.shape[1], dtype=bool)
        return z, z

    d_pplus = mat.p_plus_indep[cand_idx] - mat.p_plus_indep[std_idx]
    d_tcp = mat.tcp_eot[cand_idx] - mat.tcp_eot[std_idx]
    h1b = d_pplus > 0.005
    h1a = (d_tcp > 0.005) & (strict_improve_oar or oar_ok)
    return h1b, h1a


def lock_set_a_candidates(
    config_id: str,
    pool: list[CandidateSchedule],
    draws_set_a: dict[str, np.ndarray],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    stratum: str = "Moderate_Sparing",
    k_cand_max: int = 5,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Stage 1 (Set A): Lock single S*_champ (H1b) and <=5 candidates (H1a) strictly pre-Set-B."""
    g_std = standard_clinical_genome(config_id)
    std_cand = CandidateSchedule(
        schedule_id=g_std.schedule_id(), site_config=config_id, domain="primary_le_8Gy",
        genome=g_std, source_tag="S_std", pre_set_a_p_plus=0.0, pre_set_a_log10_n=0.0,
    )
    all_cands = [std_cand, *pool]
    mat_a = evaluate_candidates_posterior_cuda(
        config_id, [c.genome for c in all_cands], draws_set_a,
        cohort=cohort, stratum=stratum, device=device,
    )
    e_tcp_std = float(np.mean(mat_a.tcp_eot[0]))
    elig_idx: list[int] = []
    for i in range(1, len(all_cands)):
        if not bool(mat_a.is_feasible[i]):
            continue
        if float(np.mean(mat_a.tcp_eot[i])) >= e_tcp_std - 0.02:
            elig_idx.append(i)

    if not elig_idx:
        return {
            "config_id": config_id, "stratum": stratum,
            "status": "NO_FEASIBLE_CANDIDATE_FOUND",
            "s_std": std_cand, "h1b_champion": None, "h1a_candidates": [],
        }

    ranked = sorted(
        elig_idx,
        key=lambda i: (-float(np.mean(mat_a.p_plus_indep[i])), all_cands[i].schedule_id),
    )
    h1b_champ = all_cands[ranked[0]]
    # Deduplicate up to k_cand_max Set-A candidates, always including S*_champ first.
    h1a_cands: list[CandidateSchedule] = []
    seen_ids: set[str] = set()
    for i in ranked:
        c = all_cands[i]
        if c.schedule_id not in seen_ids:
            h1a_cands.append(c)
            seen_ids.add(c.schedule_id)
        if len(h1a_cands) >= k_cand_max:
            break

    return {
        "config_id": config_id, "stratum": stratum, "status": "LOCKED",
        "e_setA_tcp_std": round(e_tcp_std, 6),
        "e_setA_pplus_std": round(float(np.mean(mat_a.p_plus_indep[0])), 6),
        "e_setA_pplus_champ": round(float(np.mean(mat_a.p_plus_indep[ranked[0]])), 6),
        "s_std": std_cand, "h1b_champion": h1b_champ, "h1a_candidates": h1a_cands,
    }


def evaluate_set_b_h1_decisions(
    locked_a: dict[str, Any],
    draws_set_b_full: dict[str, np.ndarray],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    initial_draws: int = 1000,
    max_mcse: float = 0.010,
    confirm_prob: float = 0.95,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Stage 2 (Set B): Single-shot confirmatory H1b & H1a evaluation with adaptive MCSE guard."""
    cid = str(locked_a["config_id"])
    stratum = str(locked_a["stratum"])
    is_gbm = (cid == "4_GBM")
    if locked_a["status"] != "LOCKED" or locked_a["h1b_champion"] is None:
        return {
            "config_id": cid, "stratum": stratum, "status": "NO_FEASIBLE_CANDIDATE_FOUND",
            "h1b_confirmed": False, "h1a_confirmed": False,
            "role": "EXPLORATORY_ONLY" if is_gbm else "CONFIRMATORY",
        }

    site_id = CONFIG_SITE_MAP[cid]
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    cands: list[CandidateSchedule] = [locked_a["s_std"], *locked_a["h1a_candidates"]]
    genomes = [c.genome for c in cands]

    n_total_b = int(draws_set_b_full["alpha_s"].shape[0])
    n_use = min(initial_draws, n_total_b)
    for attempt in range(2):
        sub_draws = {k: v[:n_use] for k, v in draws_set_b_full.items()}
        mat_b = evaluate_candidates_posterior_cuda(
            cid, genomes, sub_draws, cohort=cohort, stratum=stratum, device=device
        )
        tau_map = {
            oid: specs[(site_id, oid)].tau for oid in mat_b.oar_ntcps
        }
        h1b_vec, _ = _h1_indicators(1, mat_b, 0, tau_map)
        p_h1b = float(np.mean(h1b_vec))
        mcse_h1b = compute_binary_mcse(h1b_vec)

        ind_h1a_probs: list[dict[str, Any]] = []
        union_vec = np.zeros(n_use, dtype=bool)
        for j in range(1, len(cands)):
            _, dj = _h1_indicators(j, mat_b, 0, tau_map)
            union_vec |= dj
            ind_h1a_probs.append({
                "schedule_id": cands[j].schedule_id,
                "p_setB_Dj": round(float(np.mean(dj)), 6),
                "mcse_Dj": round(compute_binary_mcse(dj), 6),
            })
        p_h1a_union = float(np.mean(union_vec))
        mcse_h1a = compute_binary_mcse(union_vec)

        if (mcse_h1b <= max_mcse and mcse_h1a <= max_mcse) or n_use >= n_total_b or attempt == 1:
            break
        n_use = n_total_b

    h1b_ok = (not is_gbm) and (p_h1b > confirm_prob) and (mcse_h1b <= max_mcse)
    h1a_ok = (not is_gbm) and (p_h1a_union > confirm_prob) and (mcse_h1a <= max_mcse)
    return {
        "config_id": cid, "stratum": stratum,
        "role": "EXPLORATORY_ONLY" if is_gbm else "CONFIRMATORY",
        "n_setB_draws_used": n_use,
        "h1b_champion_id": locked_a["h1b_champion"].schedule_id,
        "p_setB_h1b": round(p_h1b, 6), "mcse_h1b": round(mcse_h1b, 6),
        "h1b_confirmed": h1b_ok,
        "h1a_k_eff": len(cands) - 1,
        "p_setB_h1a_union": round(p_h1a_union, 6), "mcse_h1a_union": round(mcse_h1a, 6),
        "h1a_confirmed": h1a_ok,
        "h1a_individual_Dj": ind_h1a_probs,
        "e_setB_delta_p_plus": round(float(np.mean(mat_b.p_plus_indep[1] - mat_b.p_plus_indep[0])), 6),  # noqa: E501
        "e_setB_delta_tcp": round(float(np.mean(mat_b.tcp_eot[1] - mat_b.tcp_eot[0])), 6),
        "n47_e_setB_p_plus": (
            round(float(np.mean(mat_b.n47_p_plus_mean[1])), 6)
            if mat_b.n47_p_plus_mean is not None else None
        ),
    }


@torch.inference_mode()
def evaluate_6_operating_points_config(
    config_id: str,
    champ: CandidateSchedule,
    draws: dict[str, np.ndarray],
    *,
    p_bases: tuple[float, ...] = (0.50, 0.70, 0.85),
    n0_fixed_list: tuple[float, ...] = (1e6, 1e7, 1e8),
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all 6 non-crossed operating-point sensitivity scenarios (Arm A & Arm B)."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    site_id = CONFIG_SITE_MAP[config_id]
    base_kin = load_site_kinetics_dict()[site_id]
    g_std = standard_clinical_genome(config_id)
    n_draws = int(draws["alpha_s"].shape[0])
    dr_t = {k: torch.tensor(v, dtype=torch.float64, device=dev) for k, v in draws.items()}

    def _run_batch(g: Any, n0_vec: torch.Tensor) -> np.ndarray:
        n = g.n_active
        d = torch.tensor(g.doses[None, :], dtype=torch.float64, device=dev).expand(n_draws, n)
        t = torch.tensor(g.to_start_times()[None, :], dtype=torch.float64, device=dev).expand(n_draws, n)  # noqa: E501
        dr = torch.tensor(g.dose_rates[None, :], dtype=torch.float64, device=dev).expand(n_draws, n)
        m = torch.ones((n_draws, n), dtype=torch.bool, device=dev)
        bk = BatchedSiteKinetics(
            base=base_kin, n0_default=n0_vec, alpha_s=dr_t["alpha_s"], rho_t_gy=dr_t["rho_t_gy"],
            t_k_h=dr_t["t_k_h"], t_eff_h=dr_t["t_eff_h"], t_half_t_h=dr_t["t_half_t_h"],
            oer_alpha=dr_t["oer_alpha"], oer_beta=dr_t["oer_beta"],
            f_s0=dr_t["f_s0"], f_r0=dr_t["f_r0"], f_h0=dr_t["f_h0"],
        )
        ode = simulate_tumor_ode_fused_cuda(d, t, dr, bk, mask=m, dt_sub=0.25)
        return ode.tcp_eot.cpu().numpy()

    # Compute S_surv(S_std) under N0=1e7 reference.
    n0_ref = torch.full((n_draws,), 1e7, dtype=torch.float64, device=dev)
    d_s = torch.tensor(g_std.doses[None, :], dtype=torch.float64, device=dev).expand(n_draws, g_std.n_active)  # noqa: E501
    t_s = torch.tensor(g_std.to_start_times()[None, :], dtype=torch.float64, device=dev).expand(n_draws, g_std.n_active)  # noqa: E501
    dr_s = torch.tensor(g_std.dose_rates[None, :], dtype=torch.float64, device=dev).expand(n_draws, g_std.n_active)  # noqa: E501
    m_s = torch.ones_like(d_s, dtype=torch.bool)
    bk_ref = BatchedSiteKinetics(
        base=base_kin, n0_default=n0_ref, alpha_s=dr_t["alpha_s"], rho_t_gy=dr_t["rho_t_gy"],
        t_k_h=dr_t["t_k_h"], t_eff_h=dr_t["t_eff_h"], t_half_t_h=dr_t["t_half_t_h"],
        oer_alpha=dr_t["oer_alpha"], oer_beta=dr_t["oer_beta"],
        f_s0=dr_t["f_s0"], f_r0=dr_t["f_r0"], f_h0=dr_t["f_h0"],
    )
    u_surv = torch.clamp(
        simulate_tumor_ode_fused_cuda(d_s, t_s, dr_s, bk_ref, mask=m_s, dt_sub=0.25).n_surv / 1e7,
        min=1e-30,
    )

    rows: list[dict[str, Any]] = []
    for pb in p_bases:
        n0_raw = -torch.log(torch.full_like(u_surv, pb)) / u_surv
        was_clipped = (n0_raw < 1e5) | (n0_raw > 1e10)
        f_clip = float(was_clipped.to(torch.float64).mean().item())
        n0_clip = torch.clamp(n0_raw, min=1e5, max=1e10)
        tcp_std_all = _run_batch(g_std, n0_clip)
        tcp_ch_all = _run_batch(champ.genome, n0_clip)
        unclip_mask = (~was_clipped).cpu().numpy()
        flag = "PRIOR_RANGE_CLIPPING_GT_5PCT" if f_clip > 0.05 else "OK"
        delta_all = float(np.mean(tcp_ch_all - tcp_std_all))
        delta_unclip = (
            float(np.mean((tcp_ch_all - tcp_std_all)[unclip_mask]))
            if np.any(unclip_mask) else float("nan")
        )
        rows.append({
            "config_id": config_id, "arm": "Arm_A", "scenario": f"p_base={pb:.2f}",
            "f_clip": round(f_clip, 6), "flag": flag,
            "unclipped_draws_available": int(np.sum(unclip_mask)),
            "e_tcp_std": round(float(np.mean(tcp_std_all)), 6),
            "e_tcp_champ": round(float(np.mean(tcp_ch_all)), 6),
            "e_delta_tcp_all_draws": round(delta_all, 6),
            "e_delta_tcp_unclipped": round(delta_unclip, 6) if np.isfinite(delta_unclip) else None,
        })

    for n0_val in n0_fixed_list:
        n0_t = torch.full((n_draws,), n0_val, dtype=torch.float64, device=dev)
        tcp_std = _run_batch(g_std, n0_t)
        tcp_ch = _run_batch(champ.genome, n0_t)
        rows.append({
            "config_id": config_id, "arm": "Arm_B", "scenario": f"N0={n0_val:.0e}",
            "f_clip": 0.0, "flag": "OK", "unclipped_draws_available": n_draws,
            "e_tcp_std": round(float(np.mean(tcp_std)), 6),
            "e_tcp_champ": round(float(np.mean(tcp_ch)), 6),
            "e_delta_tcp_all_draws": round(float(np.mean(tcp_ch - tcp_std)), 6),
            "e_delta_tcp_unclipped": round(float(np.mean(tcp_ch - tcp_std)), 6),
        })
    return rows
