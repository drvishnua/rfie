"""Vectorized GPU 2,000-particle Student-t Liu-West causal adaptive MPC controller."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy import stats
from scipy.stats import qmc
from torch import Tensor

from rfie.calibration.bayesian_models import sample_site_posterior_draws
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.physics.tumor_ode_lookahead_cuda import simulate_tumor_ode_lookahead_tcp_cuda
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.search.tier2_init import ScheduleGenome, pack_genomes_padded
from rfie.simulation.mpc_particle_filter import (
    eval_oars_vp as _eval_oars_vp,
)
from rfie.simulation.mpc_particle_filter import (
    liu_west_rejuvenate,
    student_t_dual_loglik,
    systematic_resample,
)
from rfie.simulation.mpc_temporal_actions import (
    ACTION_SPECS,
    build_temporal_candidate_batch,
    is_temporal_schedule_feasible,
    select_safe_action_with_fallback,
)
from rfie.simulation.mpc_virtual_patients import (
    PairedVirtualCohort,
    correlated_copula_uniforms,
    slice_virtual_cohort,
)


@dataclass(frozen=True)
class MpcSimulationResult:
    """Paired arm outcomes across V virtual patients for one config."""

    tcp_std: np.ndarray        # [V]
    tcp_mpc: np.ndarray        # [V]
    tcp_ol: np.ndarray         # [V]
    p_plus_std: np.ndarray     # [V]
    p_plus_mpc: np.ndarray     # [V]
    p_plus_ol: np.ndarray      # [V]
    tox_std: np.ndarray        # [V, K_oars] bool
    tox_mpc: np.ndarray        # [V, K_oars] bool
    tox_ol: np.ndarray         # [V, K_oars] bool
    d_delivered_mpc: np.ndarray  # [V, n_fx]
    ntcp_std: np.ndarray | None = None
    ntcp_mpc: np.ndarray | None = None
    t_delivered_mpc: np.ndarray | None = None
    dr_delivered_mpc: np.ndarray | None = None
    m_delivered_mpc: np.ndarray | None = None
    temporal_action_counts: dict[str, int] = field(default_factory=dict)
    fallback_count: int = 0
    total_decisions: int = 0
    mean_pred_comp_corr: float = 0.0
    mean_pred_comp_indep: float = 0.0
    no_safe_telemetry: dict[str, int] = field(default_factory=dict)


def _eval_ode_chunked(
    d_t: Tensor,
    t_t: Tensor,
    dr_t: Tensor,
    m_t: Tensor,
    sched_idx: Tensor,
    base_kin: Any,
    kin: dict[str, Tensor],
    dev: torch.device,
    chunk_size: int = 131072,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run batched-param CUDA ODE in safe VRAM chunks, returning (v_true, h_true, tcp_eot)."""
    total = int(sched_idx.shape[0])
    v_out = torch.empty(total, dtype=torch.float64, device=dev)
    h_out = torch.empty(total, dtype=torch.float64, device=dev)
    tcp_out = torch.empty(total, dtype=torch.float64, device=dev)
    for s0 in range(0, total, chunk_size):
        s1 = min(total, s0 + chunk_size)
        ode = simulate_tumor_ode_batched_params_cuda(
            d_t, t_t, dr_t, m_t, sched_idx[s0:s1], base_kin,
            n0=kin["n0_default"][s0:s1], alpha_s=kin["alpha_s"][s0:s1],
            rho_t_gy=kin["rho_t_gy"][s0:s1], t_k_h=kin["t_k_h"][s0:s1],
            t_eff_h=kin["t_eff_h"][s0:s1], t_half_t_h=kin["t_half_t_h"][s0:s1],
            oer_alpha=kin["oer_alpha"][s0:s1], oer_beta=kin["oer_beta"][s0:s1],
            f_s0=kin["f_s0"][s0:s1], f_r0=kin["f_r0"][s0:s1], f_h0=kin["f_h0"][s0:s1],
            dt_sub=0.25,
        )
        v_out[s0:s1] = (ode.n_surv + base_kin.eta_d * ode.n_d) / max(base_kin.rho_clon_per_cc, 1.0)
        h_out[s0:s1] = torch.clamp(ode.n_h / torch.clamp(ode.n_surv, min=1e-12), 1e-4, 1.0 - 1e-4)
        tcp_out[s0:s1] = ode.tcp_eot
    return v_out, h_out, tcp_out


def _eval_arm(
    vp_c: PairedVirtualCohort,
    vp_idx: Tensor,
    vp_t: dict[str, Tensor],
    case_t: Tensor,
    base_kin: Any,
    cohort: OpenKbpHnsccCohort | None,
    dev: torch.device,
    g: ScheduleGenome | None,
    d_mpc: np.ndarray,
    t_mpc: np.ndarray,
    dr_mpc: np.ndarray,
    m_mpc: np.ndarray,
    is_mpc: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v = vp_c.v_patients
    if is_mpc:
        d_a = torch.tensor(d_mpc, dtype=torch.float64, device=dev)
        t_a = torch.tensor(t_mpc, dtype=torch.float64, device=dev)
        dr_a = torch.tensor(dr_mpc, dtype=torch.float64, device=dev)
        m_a = torch.tensor(m_mpc, dtype=torch.bool, device=dev)
    else:
        assert g is not None
        dp, tp, drp, mp = pack_genomes_padded([g])
        d_a = torch.tensor(dp, dtype=torch.float64, device=dev).expand(v, -1)
        t_a = torch.tensor(tp, dtype=torch.float64, device=dev).expand(v, -1)
        dr_a = torch.tensor(drp, dtype=torch.float64, device=dev).expand(v, -1)
        m_a = torch.tensor(mp, dtype=torch.bool, device=dev).expand(v, -1)
    _, _, tcp_t = _eval_ode_chunked(d_a, t_a, dr_a, m_a, vp_idx, base_kin, vp_t, dev)
    nt_t = _eval_oars_vp(vp_c, d_a, t_a, dr_a, m_a, case_t, cohort, dev, apply_inner_re=True)
    tcp_np, nt_np = tcp_t.cpu().numpy(), nt_t.cpu().numpy()
    return tcp_np, tcp_np * np.prod(1.0 - nt_np, axis=1), nt_np > vp_c.u_tox, nt_np


@torch.inference_mode()
def run_mpc_simulation(
    vp: PairedVirtualCohort,
    g_std: ScheduleGenome,
    g_ol: ScheduleGenome,
    posterior_draws: np.ndarray,
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    n_particles: int = 2000,
    sigma_obs: float = 0.12,
    sigma_h: float = 0.35,
    student_t_df: float = 4.0,
    seed: int = 202699,
    device: torch.device | None = None,
    vp_chunk_size: int = 500,
) -> MpcSimulationResult:
    """Run causal full-posterior Student-t Liu-West temporal+dose MPC (VRAM-chunked)."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    v_tot = vp.v_patients
    base_kin = load_site_kinetics_dict()[vp.site_id]
    pf_all = sample_site_posterior_draws(vp.site_id, posterior_draws, seed=seed + 7, n_draws=v_tot * n_particles)  # noqa: E501

    d_base, t_base, dr_base, m_base = pack_genomes_padded([g_ol])
    n_fx = int(g_ol.n_active)
    k_org = len(vp.organ_specs)
    weeks = np.floor(t_base[0, :n_fx] / 168.0).astype(int)
    unique_wks = sorted(set(weeks.tolist()))
    tau_vec = torch.tensor([float(sp["tau"]) for sp in vp.organ_specs], dtype=torch.float64, device=dev)  # noqa: E501
    is_serial = torch.tensor([float(sp["tau"]) <= 0.01 for sp in vp.organ_specs], dtype=torch.bool, device=dev)  # noqa: E501
    dp_s, tp_s, drp_s, mp_s = pack_genomes_padded([g_std])
    u_sobol = qmc.Sobol(d=k_org, scramble=True, seed=seed + 555).random(1024)
    u_pred_t = torch.tensor(correlated_copula_uniforms(stats.norm.ppf(np.clip(u_sobol, 1e-9, 1.0 - 1e-9)), rho_event=0.25), dtype=torch.float64, device=dev)  # noqa: E501

    act_counts: dict[str, int] = {nm: 0 for nm, _, _ in ACTION_SPECS}
    no_safe_tel: dict[str, int] = {}
    fallback_cnt, total_dec, n_act = 0, 0, len(ACTION_SPECS)
    pred_corr_sum, pred_indep_sum, pred_weight_sum = 0.0, 0.0, 0
    tcp_s_all, tcp_m_all, tcp_o_all = np.empty(v_tot), np.empty(v_tot), np.empty(v_tot)
    pp_s_all, pp_m_all, pp_o_all = np.empty(v_tot), np.empty(v_tot), np.empty(v_tot)
    tox_s_all = np.empty((v_tot, k_org), dtype=bool)
    tox_m_all = np.empty((v_tot, k_org), dtype=bool)
    tox_o_all = np.empty((v_tot, k_org), dtype=bool)
    nt_s_all, nt_m_all = np.empty((v_tot, k_org)), np.empty((v_tot, k_org))
    d_deliv_all = np.empty((v_tot, n_fx), dtype=np.float64)
    t_deliv_all = np.empty((v_tot, n_fx), dtype=np.float64)
    dr_deliv_all = np.empty((v_tot, n_fx), dtype=np.float64)
    m_deliv_all = np.empty((v_tot, n_fx), dtype=bool)

    ch_sz = max(1, int(vp_chunk_size))
    for i0 in range(0, v_tot, ch_sz):
        i1 = min(v_tot, i0 + ch_sz)
        v = i1 - i0
        vp_c = slice_virtual_cohort(vp, i0, i1)
        pf_t = {k: torch.tensor(val[i0 * n_particles : i1 * n_particles], dtype=torch.float64, device=dev) for k, val in pf_all.items()}  # noqa: E501
        vp_t = {k: torch.tensor(val, dtype=torch.float64, device=dev) for k, val in vp_c.kinetics.items()}  # noqa: E501
        log_w = np.full((v, n_particles), -math.log(n_particles), dtype=np.float64)
        w_pf = np.full((v, n_particles), 1.0 / n_particles, dtype=np.float64)
        d_mpc, t_mpc = np.repeat(d_base[:, :n_fx], v, axis=0), np.repeat(t_base[:, :n_fx], v, axis=0)  # noqa: E501
        dr_mpc, m_mpc = np.repeat(dr_base[:, :n_fx], v, axis=0), np.repeat(m_base[:, :n_fx], v, axis=0)  # noqa: E501
        case_t = torch.tensor(vp_c.case_idx, dtype=torch.long, device=dev)
        vp_idx = torch.arange(v, dtype=torch.long, device=dev)
        pf_sched_idx = torch.repeat_interleave(vp_idx, n_particles)

        nt_std_guard = _eval_oars_vp(
            vp_c, torch.tensor(dp_s, dtype=torch.float64, device=dev).expand(v, -1),
            torch.tensor(tp_s, dtype=torch.float64, device=dev).expand(v, -1),
            torch.tensor(drp_s, dtype=torch.float64, device=dev).expand(v, -1),
            torch.tensor(mp_s, dtype=torch.bool, device=dev).expand(v, -1),
            case_t, cohort, dev, apply_inner_re=False, guard_mode=True,
        )
        comp_std_guard = (nt_std_guard.unsqueeze(1) > u_pred_t.unsqueeze(0)).any(dim=2).to(torch.float64).mean(dim=1)  # noqa: E501
        comp_cap = torch.minimum(torch.full_like(comp_std_guard, 0.085), comp_std_guard + 0.005)
        ser_cap = torch.minimum(torch.full_like(nt_std_guard, 0.005), nt_std_guard + 0.002)
        oar_cap_per_vp = torch.where(is_serial.unsqueeze(0), ser_cap, tau_vec.unsqueeze(0))

        for w_i, wk in enumerate(unique_wks[:-1]):
            end_k = int(np.max(np.where(weeks <= wk)[0])) + 1
            if end_k >= n_fx:
                break
            d_pre = torch.tensor(d_mpc[:, :end_k], dtype=torch.float64, device=dev)
            t_pre = torch.tensor(t_mpc[:, :end_k], dtype=torch.float64, device=dev)
            dr_pre = torch.tensor(dr_mpc[:, :end_k], dtype=torch.float64, device=dev)
            m_pre = torch.tensor(m_mpc[:, :end_k], dtype=torch.bool, device=dev)
            v_true_w, h_true_w, _ = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, vp_idx, base_kin, vp_t, dev)  # noqa: E501
            w_slot = min(w_i, 11)
            v_obs_w = v_true_w.cpu().numpy() * np.exp(vp_c.obs_noise_v_log[:, w_slot])
            h_tc = np.clip(h_true_w.cpu().numpy(), 1e-4, 1.0 - 1e-4)
            h_obs_w = 1.0 / (1.0 + np.exp(-np.clip(np.log(h_tc / (1.0 - h_tc)) + vp_c.obs_noise_h_logit[:, w_slot], -20.0, 20.0)))  # noqa: E501

            v_pf_w, h_pf_w, tcp_pf_w = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, pf_sched_idx, base_kin, pf_t, dev)  # noqa: E501
            log_w = log_w + student_t_dual_loglik(
                v_pf_w.cpu().numpy().reshape(v, n_particles), h_pf_w.cpu().numpy().reshape(v, n_particles),  # noqa: E501
                v_obs_w, h_obs_w, vp_c.mask_v[:, w_slot], vp_c.mask_h[:, w_slot],
                df=student_t_df, sigma_v=sigma_obs, sigma_h=sigma_h,
            )
            log_w -= np.max(log_w, axis=1, keepdims=True)
            w_pf = np.exp(log_w)
            w_pf /= np.sum(w_pf, axis=1, keepdims=True)
            ess_pf = 1.0 / np.sum(w_pf ** 2, axis=1)
            need_res = ess_pf < (0.5 * n_particles)
            if np.any(need_res):
                rows = np.where(need_res)[0]
                for lv in rows:
                    rng_lv = np.random.default_rng(seed + 100000 * (w_i + 1) + (i0 + int(lv)))
                    r_one = systematic_resample(w_pf[lv : lv + 1], rng_lv)
                    liu_west_rejuvenate(pf_t, w_pf, r_one, np.array([int(lv)]), rng_lv, delta=0.98)
                log_w[rows] = -math.log(n_particles)
                w_pf[rows] = 1.0 / n_particles
                rows_t = torch.tensor(rows, dtype=torch.long, device=dev)
                p_rejuv = torch.repeat_interleave(rows_t * n_particles, n_particles) + torch.arange(n_particles, device=dev).repeat(int(rows.shape[0]))  # noqa: E501
                _, _, tcp_rejuv = _eval_ode_chunked(
                    d_pre, t_pre, dr_pre, m_pre, torch.repeat_interleave(rows_t, n_particles),
                    base_kin, {k: arr[p_rejuv] for k, arr in pf_t.items()}, dev,
                )
                tcp_pf_w.view(v, n_particles)[rows_t] = tcp_rejuv.view(int(rows.shape[0]), n_particles)  # noqa: E501

            e_tcp_w = np.sum(tcp_pf_w.cpu().numpy().reshape(v, n_particles) * w_pf, axis=1)
            d_cands, t_cands, dr_cands, m_cands, early_ok = build_temporal_candidate_batch(d_mpc, t_mpc, dr_mpc, m_mpc, end_k, e_tcp_w)  # noqa: E501
            d_flat = torch.tensor(d_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
            t_flat = torch.tensor(t_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
            dr_flat = torch.tensor(dr_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)  # noqa: E501
            m_flat = torch.tensor(m_cands.reshape(v * n_act, n_fx), dtype=torch.bool, device=dev)
            oar_nt = _eval_oars_vp(vp_c, d_flat, t_flat, dr_flat, m_flat, torch.repeat_interleave(case_t, n_act), cohort, dev, apply_inner_re=False, guard_mode=True).view(v, n_act, k_org)  # noqa: E501
            p_comp_indep = 1.0 - (1.0 - oar_nt).prod(dim=2)
            p_comp_pred = (oar_nt.unsqueeze(2) > u_pred_t.view(1, 1, 1024, -1)).any(dim=3).to(torch.float64).mean(dim=2)  # noqa: E501
            pred_corr_sum += float(p_comp_pred.mean().item()) * v
            pred_indep_sum += float(p_comp_indep.mean().item()) * v
            pred_weight_sum += v
            oar_ok = (oar_nt <= oar_cap_per_vp.unsqueeze(1)).all(dim=2)
            comp_ok = p_comp_pred <= comp_cap.unsqueeze(1)
            feas_act = oar_ok & comp_ok
            sched_feas_np = np.ones((v, n_act), dtype=bool)
            for vi_f in range(v):
                for ai_f in range(n_act):
                    sched_feas_np[vi_f, ai_f] = is_temporal_schedule_feasible(
                        d_cands[vi_f, ai_f], t_cands[vi_f, ai_f], dr_cands[vi_f, ai_f], m_cands[vi_f, ai_f], action_name=ACTION_SPECS[ai_f][0],  # noqa: E501
                    )
            feas_np = feas_act.cpu().numpy() & sched_feas_np

            e_tcp = np.zeros((v, n_act), dtype=np.float64)
            e_tcp[:, -1] = e_tcp_w
            run_mask = feas_np.copy()
            run_mask[:, -1] = False
            va_pairs = np.argwhere(run_mask)
            if va_pairs.shape[0] > 0:
                v_ids = torch.tensor(va_pairs[:, 0], dtype=torch.long, device=dev)
                a_ids = torch.tensor(va_pairs[:, 1], dtype=torch.long, device=dev)
                sched_idx_full = torch.repeat_interleave(v_ids * n_act + a_ids, n_particles)
                p_base = torch.repeat_interleave(v_ids * n_particles, n_particles) + torch.arange(n_particles, device=dev).repeat(va_pairs.shape[0])  # noqa: E501
                tcp_sub = torch.empty(int(sched_idx_full.shape[0]), dtype=torch.float64, device=dev)
                for s0 in range(0, int(sched_idx_full.shape[0]), 524288):
                    s1 = min(int(sched_idx_full.shape[0]), s0 + 524288)
                    pb_s = p_base[s0:s1]
                    tcp_sub[s0:s1] = simulate_tumor_ode_lookahead_tcp_cuda(
                        d_flat, t_flat, dr_flat, m_flat, sched_idx_full[s0:s1], base_kin, {k: arr[pb_s] for k, arr in pf_t.items()}, dt_sub=0.5,  # noqa: E501
                    )
                e_tcp[va_pairs[:, 0], va_pairs[:, 1]] = (tcp_sub.view(va_pairs.shape[0], n_particles) * torch.tensor(w_pf, dtype=torch.float64, device=dev)[v_ids]).sum(dim=1).cpu().numpy()  # noqa: E501

            best_a, fb_used = select_safe_action_with_fallback(
                feas_np, e_tcp, p_comp_pred.cpu().numpy(), comp_std_guard.cpu().numpy(), early_ok,
                sched_feas=sched_feas_np, oar_ok=oar_ok.cpu().numpy(),
                comp_ok=comp_ok.cpu().numpy(), telemetry_out=no_safe_tel,
            )
            fallback_cnt += int(np.sum(fb_used))
            total_dec += v
            for ai in best_a:
                act_counts[ACTION_SPECS[int(ai)][0]] += 1
            rows_v = np.arange(v)
            d_mpc[:, end_k:] = d_cands[rows_v, best_a, end_k:]
            t_mpc[:, end_k:] = t_cands[rows_v, best_a, end_k:]
            dr_mpc[:, end_k:] = dr_cands[rows_v, best_a, end_k:]
            m_mpc[:, end_k:] = m_cands[rows_v, best_a, end_k:]

        tcp_s_all[i0:i1], pp_s_all[i0:i1], tox_s_all[i0:i1], nt_s_all[i0:i1] = _eval_arm(
            vp_c, vp_idx, vp_t, case_t, base_kin, cohort, dev, g_std, d_mpc, t_mpc, dr_mpc, m_mpc,
        )
        tcp_m_all[i0:i1], pp_m_all[i0:i1], tox_m_all[i0:i1], nt_m_all[i0:i1] = _eval_arm(
            vp_c, vp_idx, vp_t, case_t, base_kin, cohort, dev, None, d_mpc, t_mpc, dr_mpc, m_mpc, is_mpc=True,  # noqa: E501
        )
        tcp_o_all[i0:i1], pp_o_all[i0:i1], tox_o_all[i0:i1], _ = _eval_arm(
            vp_c, vp_idx, vp_t, case_t, base_kin, cohort, dev, g_ol, d_mpc, t_mpc, dr_mpc, m_mpc,
        )
        d_deliv_all[i0:i1], t_deliv_all[i0:i1], dr_deliv_all[i0:i1], m_deliv_all[i0:i1] = d_mpc, t_mpc, dr_mpc, m_mpc  # noqa: E501
        del pf_t, vp_t
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return MpcSimulationResult(
        tcp_std=tcp_s_all, tcp_mpc=tcp_m_all, tcp_ol=tcp_o_all, p_plus_std=pp_s_all, p_plus_mpc=pp_m_all, p_plus_ol=pp_o_all,  # noqa: E501
        tox_std=tox_s_all, tox_mpc=tox_m_all, tox_ol=tox_o_all,
        ntcp_std=nt_s_all, ntcp_mpc=nt_m_all,
        d_delivered_mpc=d_deliv_all, t_delivered_mpc=t_deliv_all, dr_delivered_mpc=dr_deliv_all, m_delivered_mpc=m_deliv_all,  # noqa: E501
        temporal_action_counts=act_counts, fallback_count=fallback_cnt, total_decisions=total_dec,
        mean_pred_comp_corr=round(pred_corr_sum / max(pred_weight_sum, 1), 6),
        mean_pred_comp_indep=round(pred_indep_sum / max(pred_weight_sum, 1), 6),
        no_safe_telemetry=no_safe_tel,
    )
