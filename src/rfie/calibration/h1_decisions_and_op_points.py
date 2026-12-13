"""Set A locking, single-shot Set B H1b/H1a decisions, & 6 operating-point scenarios."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rfie.calibration.bayesian_models import compute_chain_binary_mcse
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


def _schedule_summary_attrs(
    cand: CandidateSchedule, mat: Any, idx: int, std_idx: int
) -> dict[str, Any]:
    g = cand.genome
    max_oar = max(float(v[idx]) for v in mat.oar_ntcps.values()) if mat.oar_ntcps else 0.0
    std_oar = max(float(v[std_idx]) for v in mat.oar_ntcps.values()) if mat.oar_ntcps else 0.0
    return {
        "schedule_id": cand.schedule_id,
        "n_active": int(g.n_active),
        "max_dose_gy": round(float(np.max(g.doses)), 4),
        "total_dose_gy": round(float(np.sum(g.doses)), 4),
        "ott_days": round(float(mat.ott_days[idx]), 4),
        "max_oar_ntcp": round(max_oar, 6),
        "s_std_max_oar_ntcp": round(std_oar, 6),
    }


def _h1_indicators(
    cand_idx: int,
    mat: Any,
    std_idx: int,
    tau_by_oar: dict[str, float],
    *,
    non_worsen_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-draw binary H1b, H1b-tau-only diagnostic, and H1a dominance indicators."""
    ott_ok = float(mat.ott_days[cand_idx]) <= float(mat.ott_days[std_idx]) + non_worsen_tol
    oar_ok = bool(mat.is_feasible[cand_idx])
    tau_only_ok = oar_ok and ott_ok
    strict_improve_oar = False
    for oid, tau_o in tau_by_oar.items():
        c_val = float(mat.oar_ntcps[oid][cand_idx])
        s_val = float(mat.oar_ntcps[oid][std_idx])
        if c_val > tau_o:
            tau_only_ok = False
        if c_val > min(tau_o, s_val + non_worsen_tol):
            oar_ok = False
        if c_val < s_val - 0.005:
            strict_improve_oar = True

    d_pplus = mat.p_plus_indep[cand_idx] - mat.p_plus_indep[std_idx]
    h1b_tau_only = (d_pplus > 0.005) if tau_only_ok else np.zeros(mat.tcp_eot.shape[1], dtype=bool)
    if not (ott_ok and oar_ok):
        z = np.zeros(mat.tcp_eot.shape[1], dtype=bool)
        return z, h1b_tau_only, z

    d_tcp = mat.tcp_eot[cand_idx] - mat.tcp_eot[std_idx]
    h1b = d_pplus > 0.005
    h1a = (d_tcp > 0.005) & (strict_improve_oar or oar_ok)
    return h1b, h1b_tau_only, h1a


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
    champ_attrs = _schedule_summary_attrs(h1b_champ, mat_a, ranked[0], 0)

    # H1a (Set A ONLY): Slot 1 = S*_champ; Slots 2..5 = top 4 maximizing P_SetA(D_j).
    site_id = CONFIG_SITE_MAP[config_id]
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    tau_map = {oid: specs[(site_id, oid)].tau for oid in mat_a.oar_ntcps}
    h1a_scored: list[tuple[float, float, str, CandidateSchedule]] = []
    for i in elig_idx:
        if all_cands[i].schedule_id == h1b_champ.schedule_id:
            continue
        _, _, dj_a = _h1_indicators(i, mat_a, 0, tau_map)
        e_dpp = float(np.mean(mat_a.p_plus_indep[i] - mat_a.p_plus_indep[0]))
        h1a_scored.append((float(np.mean(dj_a)), e_dpp, all_cands[i].schedule_id, all_cands[i]))
    h1a_scored.sort(key=lambda x: (-x[0], -x[1], x[2]))

    h1a_cands: list[CandidateSchedule] = [h1b_champ]
    seen_ids: set[str] = {h1b_champ.schedule_id}
    for _, _, sid, c in h1a_scored:
        if sid not in seen_ids:
            h1a_cands.append(c)
            seen_ids.add(sid)
        if len(h1a_cands) >= k_cand_max:
            break

    return {
        "config_id": config_id, "stratum": stratum, "status": "LOCKED",
        "e_setA_tcp_std": round(e_tcp_std, 6),
        "e_setA_pplus_std": round(float(np.mean(mat_a.p_plus_indep[0])), 6),
        "e_setA_pplus_champ": round(float(np.mean(mat_a.p_plus_indep[ranked[0]])), 6),
        "champion_schedule": champ_attrs,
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

    n_total_b = (int(draws_set_b_full["alpha_s"].shape[0]) // 4) * 4
    steps_b = list(dict.fromkeys([
        max(4, (min(initial_draws, n_total_b) // 4) * 4),
        max(4, (min(2000, n_total_b) // 4) * 4),
        n_total_b,
    ]))
    for n_use in steps_b:
        sub_draws = {k: v[:n_use] for k, v in draws_set_b_full.items()}
        mat_b = evaluate_candidates_posterior_cuda(
            cid, genomes, sub_draws, cohort=cohort, stratum=stratum, device=device
        )
        tau_map = {
            oid: specs[(site_id, oid)].tau for oid in mat_b.oar_ntcps
        }
        h1b_vec, h1b_tau_vec, _ = _h1_indicators(1, mat_b, 0, tau_map)
        st_h1b = compute_chain_binary_mcse(h1b_vec.reshape(-1, 4).T)
        st_tau = compute_chain_binary_mcse(h1b_tau_vec.reshape(-1, 4).T)

        ind_h1a_probs: list[dict[str, Any]] = []
        union_vec = np.zeros(n_use, dtype=bool)
        for j in range(1, len(cands)):
            _, _, dj = _h1_indicators(j, mat_b, 0, tau_map)
            union_vec |= dj
            st_dj = compute_chain_binary_mcse(dj.reshape(-1, 4).T)
            role_j = "h1b_champion" if j == 1 else ("best_h1a" if j == 2 else "h1a_candidate")
            max_oar_j = float(np.mean(np.max(np.stack([v[j] for v in mat_b.oar_ntcps.values()], axis=0), axis=0)))  # noqa: E501
            ind_h1a_probs.append({
                "schedule_id": cands[j].schedule_id, "role": role_j,
                "k_success": int(st_dj["k_success"]), "k_success_Dj": int(st_dj["k_success"]),
                "n_draws": int(st_dj["n_draws"]),
                "p_setB_Dj": st_dj["p_hat"],
                "ess_binary": st_dj["ess_binary"], "ess_binary_Dj": st_dj["ess_binary"],
                "mcse_Dj": st_dj["mcse_ess"],
                "ci95_low": st_dj["ci95_low"], "ci95_high": st_dj["ci95_high"],
                "ci95_low_Dj": st_dj["ci95_low"], "ci95_high_Dj": st_dj["ci95_high"],
                "mcse_effective": st_dj["mcse_effective"],
                "e_setB_tcp": round(float(np.mean(mat_b.tcp_eot[j])), 6),
                "e_setB_p_plus": round(float(np.mean(mat_b.p_plus_indep[j])), 6),
                "e_setB_delta_tcp": round(float(np.mean(mat_b.tcp_eot[j] - mat_b.tcp_eot[0])), 6),
                "e_setB_delta_p_plus": round(float(np.mean(mat_b.p_plus_indep[j] - mat_b.p_plus_indep[0])), 6),  # noqa: E501
                "e_setB_max_oar_ntcp": round(max_oar_j, 6),
            })
        st_h1a = compute_chain_binary_mcse(union_vec.reshape(-1, 4).T)
        p_h1b, mcse_h1b = st_h1b["p_hat"], st_h1b["mcse_ess"]
        p_h1b_tau, mcse_h1b_tau = st_tau["p_hat"], st_tau["mcse_ess"]
        p_h1a_union, mcse_h1a = st_h1a["p_hat"], st_h1a["mcse_ess"]
        ess_ok = (
            (p_h1a_union in (0.0, 1.0) or st_h1a["ess_binary"] >= 400.0)
            and (p_h1b in (0.0, 1.0) or st_h1b["ess_binary"] >= 400.0)
        )
        if mcse_h1b <= max_mcse and mcse_h1a <= max_mcse and ess_ok:
            break

    h1b_ok = (not is_gbm) and (p_h1b > confirm_prob) and (mcse_h1b <= max_mcse)
    h1a_ok = (not is_gbm) and (p_h1a_union > confirm_prob) and (mcse_h1a <= max_mcse)
    return {
        "config_id": cid, "stratum": stratum,
        "role": "EXPLORATORY_ONLY" if is_gbm else "CONFIRMATORY",
        "h1a_estimand": (
            "EXISTENTIAL_PORTFOLIO_UNION_AT_LEAST_ONE_OF_K_SCHEDULES_NOT_SINGLE_VALIDATED_SCHEDULE"
        ),
        "n_setB_draws_used": n_use,
        "h1b_champion_id": locked_a["h1b_champion"].schedule_id,
        "champion_schedule": locked_a.get("champion_schedule"),
        "p_setB_h1b": p_h1b, "mcse_h1b": mcse_h1b,
        "h1b_ess_binary": st_h1b["ess_binary"],
        "h1b_ci95": [st_h1b["ci95_low"], st_h1b["ci95_high"]],
        "h1b_mcse_effective": st_h1b["mcse_effective"],
        "h1b_confirmed": h1b_ok,
        "secondary_p_h1b_tau_only": p_h1b_tau,
        "secondary_mcse_h1b_tau_only": mcse_h1b_tau,
        "h1a_k_eff": len(cands) - 1,
        "p_setB_h1a_union": p_h1a_union, "mcse_h1a_union": mcse_h1a,
        "h1a_ess_binary": st_h1a["ess_binary"],
        "h1a_ci95": [st_h1a["ci95_low"], st_h1a["ci95_high"]],
        "h1a_mcse_effective": st_h1a["mcse_effective"],
        "h1a_confirmed": h1a_ok,
        "h1a_individual_Dj": ind_h1a_probs,
        "e_setB_delta_p_plus": ind_h1a_probs[0]["e_setB_delta_p_plus"],
        "e_setB_delta_p_plus_h1b_champion": ind_h1a_probs[0]["e_setB_delta_p_plus"],
        "e_setB_delta_p_plus_best_h1a": (
            ind_h1a_probs[1]["e_setB_delta_p_plus"]
            if len(ind_h1a_probs) > 1 else ind_h1a_probs[0]["e_setB_delta_p_plus"]
        ),
        "e_setB_delta_tcp": ind_h1a_probs[0]["e_setB_delta_tcp"],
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

    def _eval_surv_frac_at_1e7(g: Any) -> torch.Tensor:
        n = g.n_active
        d = torch.tensor(g.doses[None, :], dtype=torch.float64, device=dev).expand(n_draws, n)
        t = torch.tensor(g.to_start_times()[None, :], dtype=torch.float64, device=dev).expand(n_draws, n)  # noqa: E501
        dr = torch.tensor(g.dose_rates[None, :], dtype=torch.float64, device=dev).expand(n_draws, n)
        m = torch.ones((n_draws, n), dtype=torch.bool, device=dev)
        n0_ref = torch.full((n_draws,), 1e7, dtype=torch.float64, device=dev)
        bk = BatchedSiteKinetics(
            base=base_kin, n0_default=n0_ref, alpha_s=dr_t["alpha_s"], rho_t_gy=dr_t["rho_t_gy"],
            t_k_h=dr_t["t_k_h"], t_eff_h=dr_t["t_eff_h"], t_half_t_h=dr_t["t_half_t_h"],
            oer_alpha=dr_t["oer_alpha"], oer_beta=dr_t["oer_beta"],
            f_s0=dr_t["f_s0"], f_r0=dr_t["f_r0"], f_h0=dr_t["f_h0"],
        )
        return torch.clamp(
            simulate_tumor_ode_fused_cuda(d, t, dr, bk, mask=m, dt_sub=0.25).n_surv / 1e7,
            min=1e-30,
        )

    # Exploit exact degree-1 homogeneity in N0 (K_cap = 10*N0): evaluate S_std & champ ONCE!
    u_surv = _eval_surv_frac_at_1e7(g_std)
    u_surv_ch = _eval_surv_frac_at_1e7(champ.genome)

    rows: list[dict[str, Any]] = []
    for pb in p_bases:
        n0_raw = -torch.log(torch.full_like(u_surv, pb)) / u_surv
        was_clipped = (n0_raw < 1e5) | (n0_raw > 1e10)
        f_clip = float(was_clipped.to(torch.float64).mean().item())
        n0_clip = torch.clamp(n0_raw, min=1e5, max=1e10)
        tcp_std_all = torch.exp(-n0_clip * u_surv).cpu().numpy()
        tcp_ch_all = torch.exp(-n0_clip * u_surv_ch).cpu().numpy()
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
        tcp_std = torch.exp(-n0_val * u_surv).cpu().numpy()
        tcp_ch = torch.exp(-n0_val * u_surv_ch).cpu().numpy()
        rows.append({
            "config_id": config_id, "arm": "Arm_B", "scenario": f"N0={n0_val:.0e}",
            "f_clip": 0.0, "flag": "OK", "unclipped_draws_available": n_draws,
            "e_tcp_std": round(float(np.mean(tcp_std)), 6),
            "e_tcp_champ": round(float(np.mean(tcp_ch)), 6),
            "e_delta_tcp_all_draws": round(float(np.mean(tcp_ch - tcp_std)), 6),
            "e_delta_tcp_unclipped": round(float(np.mean(tcp_ch - tcp_std)), 6),
        })
    return rows
