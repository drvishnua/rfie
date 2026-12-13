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
from rfie.simulation.mpc_virtual_patients import PairedVirtualCohort, correlated_copula_uniforms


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
) -> MpcSimulationResult:
    """Run causal full-posterior Student-t Liu-West temporal+dose MPC."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    v = vp.v_patients
    base_kin = load_site_kinetics_dict()[vp.site_id]
    rng = np.random.default_rng(seed)

    pf_np = sample_site_posterior_draws(vp.site_id, posterior_draws, seed=seed + 7, n_draws=v * n_particles)  # noqa: E501
    pf_t = {k: torch.tensor(val, dtype=torch.float64, device=dev) for k, val in pf_np.items()}
    vp_t = {k: torch.tensor(val, dtype=torch.float64, device=dev) for k, val in vp.kinetics.items()}
    log_w = np.full((v, n_particles), -math.log(n_particles), dtype=np.float64)
    w_pf = np.full((v, n_particles), 1.0 / n_particles, dtype=np.float64)

    d_base, t_base, dr_base, m_base = pack_genomes_padded([g_ol])
    n_fx = int(g_ol.n_active)
    d_mpc = np.repeat(d_base[:, :n_fx], v, axis=0)
    t_mpc = np.repeat(t_base[:, :n_fx], v, axis=0)
    dr_mpc = np.repeat(dr_base[:, :n_fx], v, axis=0)
    m_mpc = np.repeat(m_base[:, :n_fx], v, axis=0)

    weeks = np.floor(t_base[0, :n_fx] / 168.0).astype(int)
    unique_wks = sorted(set(weeks.tolist()))
    case_t = torch.tensor(vp.case_idx, dtype=torch.long, device=dev)
    vp_idx = torch.arange(v, dtype=torch.long, device=dev)
    pf_sched_idx = torch.repeat_interleave(vp_idx, n_particles)
    tau_vec = torch.tensor([float(sp["tau"]) for sp in vp.organ_specs], dtype=torch.float64, device=dev)  # noqa: E501
    is_serial = torch.tensor([float(sp["tau"]) <= 0.01 for sp in vp.organ_specs], dtype=torch.bool, device=dev)  # noqa: E501

    dp_s, tp_s, drp_s, mp_s = pack_genomes_padded([g_std])
    nt_std_guard = _eval_oars_vp(
        vp,
        torch.tensor(dp_s, dtype=torch.float64, device=dev).expand(v, -1),
        torch.tensor(tp_s, dtype=torch.float64, device=dev).expand(v, -1),
        torch.tensor(drp_s, dtype=torch.float64, device=dev).expand(v, -1),
        torch.tensor(mp_s, dtype=torch.bool, device=dev).expand(v, -1),
        case_t, cohort, dev, apply_inner_re=False, guard_mode=True,
    )
    u_sobol = qmc.Sobol(d=len(vp.organ_specs), scramble=True, seed=seed + 555).random(1024)
    z_sobol = stats.norm.ppf(np.clip(u_sobol, 1e-9, 1.0 - 1e-9))
    u_pred_np = correlated_copula_uniforms(z_sobol, rho_event=0.25)
    u_pred_t = torch.tensor(u_pred_np, dtype=torch.float64, device=dev)
    comp_std_guard = (nt_std_guard.unsqueeze(1) > u_pred_t.unsqueeze(0)).any(dim=2).to(torch.float64).mean(dim=1)  # noqa: E501
    comp_cap = torch.minimum(torch.full_like(comp_std_guard, 0.085), comp_std_guard + 0.005)
    ser_cap = torch.minimum(torch.full_like(nt_std_guard, 0.005), nt_std_guard + 0.002)
    oar_cap_per_vp = torch.where(is_serial.unsqueeze(0), ser_cap, tau_vec.unsqueeze(0))
    pred_corr_acc, pred_indep_acc, pred_n = 0.0, 0.0, 0

    act_counts: dict[str, int] = {nm: 0 for nm, _, _ in ACTION_SPECS}
    fallback_cnt, total_dec = 0, 0
    n_act = len(ACTION_SPECS)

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
        v_obs_w = v_true_w.cpu().numpy() * np.exp(vp.obs_noise_v_log[:, w_slot])
        h_tc = np.clip(h_true_w.cpu().numpy(), 1e-4, 1.0 - 1e-4)
        lh_obs = np.log(h_tc / (1.0 - h_tc)) + vp.obs_noise_h_logit[:, w_slot]
        h_obs_w = 1.0 / (1.0 + np.exp(-np.clip(lh_obs, -20.0, 20.0)))

        v_pf_w, h_pf_w, tcp_pf_w = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, pf_sched_idx, base_kin, pf_t, dev)  # noqa: E501
        ll = student_t_dual_loglik(
            v_pf_w.cpu().numpy().reshape(v, n_particles),
            h_pf_w.cpu().numpy().reshape(v, n_particles),
            v_obs_w, h_obs_w, vp.mask_v[:, w_slot], vp.mask_h[:, w_slot],
            df=student_t_df, sigma_v=sigma_obs, sigma_h=sigma_h,
        )
        log_w = log_w + ll
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w_pf = np.exp(log_w)
        w_pf /= np.sum(w_pf, axis=1, keepdims=True)

        ess_pf = 1.0 / np.sum(w_pf ** 2, axis=1)
        need_res = ess_pf < (0.5 * n_particles)
        if np.any(need_res):
            r_idx = systematic_resample(w_pf[need_res], rng)
            rows = np.where(need_res)[0]
            liu_west_rejuvenate(pf_t, w_pf, r_idx, rows, rng, delta=0.98)
            log_w[rows] = -math.log(n_particles)
            w_pf[rows] = 1.0 / n_particles

        e_tcp_w = np.sum(tcp_pf_w.cpu().numpy().reshape(v, n_particles) * w_pf, axis=1)
        d_cands, t_cands, dr_cands, m_cands, early_ok = build_temporal_candidate_batch(
            d_mpc, t_mpc, dr_mpc, m_mpc, end_k, e_tcp_w
        )
        d_flat = torch.tensor(d_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
        t_flat = torch.tensor(t_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
        dr_flat = torch.tensor(dr_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
        m_flat = torch.tensor(m_cands.reshape(v * n_act, n_fx), dtype=torch.bool, device=dev)
        c_flat = torch.repeat_interleave(case_t, n_act)

        oar_nt = _eval_oars_vp(
            vp, d_flat, t_flat, dr_flat, m_flat, c_flat, cohort, dev,
            apply_inner_re=False, guard_mode=True,
        ).view(v, n_act, len(vp.organ_specs))
        p_comp_indep = 1.0 - (1.0 - oar_nt).prod(dim=2)
        p_comp_pred = (oar_nt.unsqueeze(2) > u_pred_t.view(1, 1, 1024, -1)).any(dim=3).to(torch.float64).mean(dim=2)  # noqa: E501
        pred_corr_acc += float(p_comp_pred.mean().item())
        pred_indep_acc += float(p_comp_indep.mean().item())
        pred_n += 1
        feas_act = (oar_nt <= oar_cap_per_vp.unsqueeze(1)).all(dim=2) & (p_comp_pred <= comp_cap.unsqueeze(1))  # noqa: E501
        sched_feas_np = np.ones((v, n_act), dtype=bool)
        for vi_f in range(v):
            for ai_f in range(n_act):
                sched_feas_np[vi_f, ai_f] = is_temporal_schedule_feasible(
                    d_cands[vi_f, ai_f],
                    t_cands[vi_f, ai_f],
                    dr_cands[vi_f, ai_f],
                    m_cands[vi_f, ai_f],
                    action_name=ACTION_SPECS[ai_f][0],
                )
        feas_np = feas_act.cpu().numpy() & sched_feas_np

        # Full-posterior expectation across ALL N_particles (zero top-K truncation) for feasible actions.  # noqa: E501
        e_tcp = np.zeros((v, n_act), dtype=np.float64)
        e_tcp[:, -1] = e_tcp_w
        run_mask = feas_np.copy()
        run_mask[:, -1] = False
        va_pairs = np.argwhere(run_mask)
        if va_pairs.shape[0] > 0:
            v_ids = torch.tensor(va_pairs[:, 0], dtype=torch.long, device=dev)
            a_ids = torch.tensor(va_pairs[:, 1], dtype=torch.long, device=dev)
            pair_sched = v_ids * n_act + a_ids
            sched_idx_full = torch.repeat_interleave(pair_sched, n_particles)
            p_base = torch.repeat_interleave(v_ids * n_particles, n_particles) + torch.arange(n_particles, device=dev).repeat(va_pairs.shape[0])  # noqa: E501
            tcp_sub = torch.empty(int(sched_idx_full.shape[0]), dtype=torch.float64, device=dev)
            for s0 in range(0, int(sched_idx_full.shape[0]), 524288):
                s1 = min(int(sched_idx_full.shape[0]), s0 + 524288)
                pb_s = p_base[s0:s1]
                pf_sub = {k: arr[pb_s] for k, arr in pf_t.items()}
                tcp_sub[s0:s1] = simulate_tumor_ode_lookahead_tcp_cuda(
                    d_flat, t_flat, dr_flat, m_flat, sched_idx_full[s0:s1], base_kin, pf_sub, dt_sub=0.5,  # noqa: E501
                )
            w_t = torch.tensor(w_pf, dtype=torch.float64, device=dev)[v_ids]
            e_vals = (tcp_sub.view(va_pairs.shape[0], n_particles) * w_t).sum(dim=1).cpu().numpy()
            e_tcp[va_pairs[:, 0], va_pairs[:, 1]] = e_vals

        best_a, fb_used = select_safe_action_with_fallback(
            feas_np,
            e_tcp,
            p_comp_pred.cpu().numpy(),
            comp_std_guard.cpu().numpy(),
            early_ok,
            sched_feas=sched_feas_np,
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

    def _eval_arm(g: ScheduleGenome | None, is_mpc: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # noqa: E501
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
        nt_t = _eval_oars_vp(vp, d_a, t_a, dr_a, m_a, case_t, cohort, dev, apply_inner_re=True)
        tcp_np, nt_np = tcp_t.cpu().numpy(), nt_t.cpu().numpy()
        return tcp_np, tcp_np * np.prod(1.0 - nt_np, axis=1), nt_np > vp.u_tox, nt_np

    tcp_s, pp_s, tox_s, nt_s = _eval_arm(g_std)
    tcp_m, pp_m, tox_m, nt_m = _eval_arm(None, is_mpc=True)
    tcp_o, pp_o, tox_o, _ = _eval_arm(g_ol)
    return MpcSimulationResult(
        tcp_std=tcp_s, tcp_mpc=tcp_m, tcp_ol=tcp_o, p_plus_std=pp_s, p_plus_mpc=pp_m, p_plus_ol=pp_o,  # noqa: E501
        tox_std=tox_s, tox_mpc=tox_m, tox_ol=tox_o, ntcp_std=nt_s, ntcp_mpc=nt_m,
        d_delivered_mpc=d_mpc, t_delivered_mpc=t_mpc, dr_delivered_mpc=dr_mpc, m_delivered_mpc=m_mpc,  # noqa: E501
        temporal_action_counts=act_counts, fallback_count=fallback_cnt, total_decisions=total_dec,
        mean_pred_comp_corr=round(pred_corr_acc / max(pred_n, 1), 6),
        mean_pred_comp_indep=round(pred_indep_acc / max(pred_n, 1), 6),
    )
