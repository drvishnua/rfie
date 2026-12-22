"""Level 2 real GPU blind adaptive MPC engine (zero oracle leakage + live EDIC guard).

Strictly reuses v1 single-owner GPU 4-state ODE, 20-bin Markov Lea-Catcheside OAR NTCP,
Liu-West (2001) Student-t particle filter, 1,024-pt scrambled Sobol correlated guard,
CRITICAL-1 post-rejuvenation TCP recomputation, CRITICAL-2 NO_SAFE_FEASIBLE_ACTION,
and true remaining-horizon posterior-weighted E[TCP] lookahead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy import stats
from scipy.stats import qmc

from rfie.calibration.bayesian_models import sample_site_posterior_draws
from rfie.level2.l2_cohorts import L2Cohort
from rfie.level2.l2_lookahead_audit import select_stratified_audit_indices
from rfie.level2.l2_mpc_guards import (
    audit_top_k_lookahead_truncation,
    merge_lookahead_audits,
    select_safe_action_l2_with_edic,
)
from rfie.level2.l2_mpc_helpers import (
    build_l2_virtual_cohort,
    check_l2_edic_ceiling,
    compute_adverse_oar_susceptibility_stress_audit,
    eval_l2_oars_vp,
    predict_remaining_horizon_etcp,
    repair_sub_ms_gap_rounding,
    summarize_l2_edic_outcomes,
)
from rfie.level2.l2_physics_core import JIN_BODY_VOLUME_CC
from rfie.physics.immune_extension import blood_fraction_factor
from rfie.simulation.mpc_particle_controller import MpcSimulationResult, _eval_ode_chunked
from rfie.simulation.mpc_particle_filter import (
    liu_west_rejuvenate,
    student_t_dual_loglik,
    systematic_resample,
)
from rfie.simulation.mpc_temporal_actions import (
    ACTION_SPECS,
    build_temporal_candidate_batch,
    is_temporal_schedule_feasible,
)
from rfie.simulation.mpc_virtual_patients import (
    PairedVirtualCohort,
    correlated_copula_uniforms,
    slice_virtual_cohort,
)

# Re-export helpers for backward compatibility with existing callers/tests.
__all__ = [
    "L2MpcTelemetry",
    "build_l2_virtual_cohort",
    "check_l2_edic_ceiling",
    "run_l2_mpc_simulation",
]


@dataclass(frozen=True)
class L2MpcTelemetry:
    """Level 2 MPC result with full EDIC / blood-pool & CRITICAL-1/2 telemetry."""

    sim: MpcSimulationResult
    vp: PairedVirtualCohort
    edic_guard_reject_count: int
    no_safe_action_count: int
    total_decision_points: int
    no_safe_action_rate: float
    residual_guard_breach_count: int
    residual_guard_breach_rate: float
    edic_residual_breach_count: int
    edic_no_safe_halt_count: int
    no_sched_feas_halt_count: int
    no_safe_non_worsening_deesc_count: int
    n_all_fail_oar_cap: int
    n_all_fail_comp_guard: int
    n_all_fail_sched_feas: int
    n_all_fail_edic_guard: int
    edic_std_median_gy: float | None
    edic_mpc_median_gy: float | None
    pct_edic_std_gt_4gy: float | None
    pct_edic_mpc_gt_4gy: float | None
    d_blood_std_median_gy: float | None
    d_blood_mpc_median_gy: float | None
    action_counts: dict[str, int]
    lookahead_truncation_audit: dict[str, Any]
    adverse_oar_susceptibility_stress_audit: dict[str, Any]
    fallback_constraint_telemetry: dict[str, int | float]


def _pack_sched(
    d_list: list[float], t_list: list[float], dr_val: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(d_list)
    d = np.asarray([d_list], dtype=np.float64)
    t = np.asarray([t_list], dtype=np.float64)
    dr = np.full((1, n), dr_val, dtype=np.float64)
    m = np.ones((1, n), dtype=bool)
    return d, t, dr, m


@torch.inference_mode()
def run_l2_mpc_simulation(
    cohort: L2Cohort,
    vp: PairedVirtualCohort,
    ol_sched: dict[str, Any],
    posterior_draws: np.ndarray,
    *,
    n_particles: int = 2000,
    vp_chunk_size: int = 500,
    m_pred_lookahead: int = 64,
    seed: int = 202612,
    device: torch.device | None = None,
    fixed_obs_override: tuple[np.ndarray, np.ndarray] | None = None,
) -> L2MpcTelemetry:
    """Run blind GPU adaptive MPC with ZERO oracle leakage & live EDIC ceiling guard."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    v_tot, base_kin, k_org = vp.v_patients, cohort.kinetics, len(cohort.oar_specs)
    # Controller particles sampled strictly independently of hidden vp.kinetics / n0_true!
    pf_all = sample_site_posterior_draws(
        cohort.site_id, posterior_draws, seed=seed + 7, n_draws=v_tot * n_particles
    )

    d_base, t_base, dr_base, m_base = _pack_sched(
        ol_sched["doses"], ol_sched["starts_h"], float(ol_sched.get("dose_rate_gy_h", 360.0))
    )
    # Guard against legacy 3-decimal JSON rounding dips (e.g. 3.999392 h -> 4.0001 h).
    t_base, _ = repair_sub_ms_gap_rounding(d_base, t_base, dr_base, min_gap_h=4.0, tol_h=0.01)
    n_fx = d_base.shape[1]
    d_std_l = [cohort.d_std_gy] * cohort.n_std
    t_std_l = [float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(cohort.n_std)]
    dp_s, tp_s, drp_s, mp_s = _pack_sched(d_std_l, t_std_l, 360.0)
    d_std_tot, f_std = cohort.n_std * cohort.d_std_gy, blood_fraction_factor(cohort.n_std)

    weeks = np.floor(t_base[0, :n_fx] / 168.0).astype(int)
    unique_wks = sorted(set(weeks.tolist()))
    tau_vec = torch.tensor([sp.tau for sp in cohort.oar_specs], dtype=torch.float64, device=dev)
    is_serial = torch.tensor([sp.tau <= 0.01 for sp in cohort.oar_specs], dtype=torch.bool, device=dev)  # noqa: E501
    u_sob = qmc.Sobol(d=k_org, scramble=True, seed=seed + 555).random(1024)
    u_pred_t = torch.tensor(
        correlated_copula_uniforms(stats.norm.ppf(np.clip(u_sob, 1e-9, 1.0 - 1e-9)), 0.25),
        dtype=torch.float64, device=dev,
    )

    bvol_np = cohort.body_volume_cc.detach().cpu().numpy() if cohort.body_volume_cc is not None else None  # noqa: E501
    mbd_np = cohort.mbd_ratio.detach().cpu().numpy() if cohort.mbd_ratio is not None else None
    mld_np = cohort.mld_ratio.detach().cpu().numpy() if cohort.mld_ratio is not None else None
    mhd_np = cohort.mhd_ratio.detach().cpu().numpy() if cohort.mhd_ratio is not None else None

    act_counts = {nm: 0 for nm, _, _ in ACTION_SPECS}
    edic_rej = fb_cnt = tot_dec = 0
    tel_w: dict[str, int] = {}
    trunc_audits: list[dict[str, Any]] = []
    aud_anat_seen: set[int] = set()
    n_chunks = max((v_tot + max(1, vp_chunk_size) - 1) // max(1, vp_chunk_size), 1)
    aud_per_slot = max(1, (256 + n_chunks * max(len(unique_wks) - 1, 1) - 1) // (n_chunks * max(len(unique_wks) - 1, 1)))  # noqa: E501
    n_act = len(ACTION_SPECS)
    tcp_s_all, tcp_m_all, tcp_o_all = np.empty(v_tot), np.empty(v_tot), np.empty(v_tot)
    pp_s_all, pp_m_all, pp_o_all = np.empty(v_tot), np.empty(v_tot), np.empty(v_tot)
    tox_s_all = np.empty((v_tot, k_org), bool)
    tox_m_all = np.empty((v_tot, k_org), bool)
    tox_o_all = np.empty((v_tot, k_org), bool)
    nt_s_all, nt_m_all = np.empty((v_tot, k_org)), np.empty((v_tot, k_org))
    d_deliv, t_deliv = np.empty((v_tot, n_fx)), np.empty((v_tot, n_fx))
    dr_deliv, m_deliv = np.empty((v_tot, n_fx)), np.empty((v_tot, n_fx), bool)
    vp_no_safe_any = np.zeros(v_tot, dtype=bool)

    for i0 in range(0, v_tot, max(1, vp_chunk_size)):
        i1 = min(v_tot, i0 + max(1, vp_chunk_size))
        v = i1 - i0
        vp_c = slice_virtual_cohort(vp, i0, i1)
        pf_t = {
            k: torch.tensor(
                val[i0 * n_particles : i1 * n_particles], dtype=torch.float64, device=dev
            )
            for k, val in pf_all.items()
        }
        vp_t = {k: torch.tensor(val, dtype=torch.float64, device=dev) for k, val in vp_c.kinetics.items()}  # noqa: E501
        log_w = np.full((v, n_particles), -math.log(n_particles))
        w_pf = np.full((v, n_particles), 1.0 / n_particles)
        d_mpc, t_mpc = np.repeat(d_base, v, axis=0), np.repeat(t_base, v, axis=0)
        dr_mpc, m_mpc = np.repeat(dr_base, v, axis=0), np.repeat(m_base, v, axis=0)
        case_t = torch.tensor(vp_c.case_idx, dtype=torch.long, device=dev)
        vp_idx = torch.arange(v, dtype=torch.long, device=dev)
        pf_sched_idx = torch.repeat_interleave(vp_idx, n_particles)

        nt_std_g = eval_l2_oars_vp(
            cohort, vp_c, torch.tensor(dp_s, device=dev).expand(v, -1),
            torch.tensor(tp_s, device=dev).expand(v, -1),
            torch.tensor(drp_s, device=dev).expand(v, -1),
            torch.tensor(mp_s, device=dev).expand(v, -1), case_t, dev, apply_inner_re=False,
        )
        comp_std_g = (nt_std_g.unsqueeze(1) > u_pred_t.unsqueeze(0)).any(dim=2).to(torch.float64).mean(dim=1)  # noqa: E501
        comp_cap = torch.minimum(torch.full_like(comp_std_g, 0.085), comp_std_g + 0.005)
        ser_cap = torch.minimum(torch.full_like(nt_std_g, 0.005), nt_std_g + 0.002)
        oar_cap = torch.where(is_serial.unsqueeze(0), ser_cap, tau_vec.unsqueeze(0))

        for w_i, wk in enumerate(unique_wks[:-1]):
            end_k = int(np.max(np.where(weeks <= wk)[0])) + 1
            if end_k >= n_fx:
                break
            d_pre = torch.tensor(d_mpc[:, :end_k], device=dev)
            t_pre = torch.tensor(t_mpc[:, :end_k], device=dev)
            dr_pre = torch.tensor(dr_mpc[:, :end_k], device=dev)
            m_pre = torch.tensor(m_mpc[:, :end_k], device=dev)
            w_slot = min(w_i, 11)
            if fixed_obs_override is not None:
                v_obs_w, h_obs_w = fixed_obs_override[0][i0:i1], fixed_obs_override[1][i0:i1]
            else:
                v_tr, h_tr, _ = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, vp_idx, base_kin, vp_t, dev)  # noqa: E501
                v_obs_w = v_tr.cpu().numpy() * np.exp(vp_c.obs_noise_v_log[:, w_slot])
                htc = np.clip(h_tr.cpu().numpy(), 1e-4, 1.0 - 1e-4)
                h_obs_w = 1.0 / (1.0 + np.exp(-np.clip(np.log(htc / (1.0 - htc)) + vp_c.obs_noise_h_logit[:, w_slot], -20.0, 20.0)))  # noqa: E501

            v_pf, h_pf, tcp_pf = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, pf_sched_idx, base_kin, pf_t, dev)  # noqa: E501
            log_w = log_w + student_t_dual_loglik(
                v_pf.cpu().numpy().reshape(v, n_particles),
                h_pf.cpu().numpy().reshape(v, n_particles),
                v_obs_w, h_obs_w, vp_c.mask_v[:, w_slot], vp_c.mask_h[:, w_slot],
            )
            log_w -= np.max(log_w, axis=1, keepdims=True)
            w_pf = np.exp(log_w)
            w_pf /= np.sum(w_pf, axis=1, keepdims=True)
            need_res = (1.0 / np.sum(w_pf ** 2, axis=1)) < (0.5 * n_particles)
            if np.any(need_res):
                rows = np.where(need_res)[0]
                for lv in rows:
                    rng_lv = np.random.default_rng(seed + 100000 * (w_i + 1) + i0 + int(lv))
                    liu_west_rejuvenate(pf_t, w_pf, systematic_resample(w_pf[lv : lv + 1], rng_lv), np.array([int(lv)]), rng_lv, delta=0.98)  # noqa: E501
                log_w[rows], w_pf[rows] = -math.log(n_particles), 1.0 / n_particles
                rt = torch.tensor(rows, dtype=torch.long, device=dev)
                pr = torch.repeat_interleave(rt * n_particles, n_particles) + torch.arange(n_particles, device=dev).repeat(int(rows.shape[0]))  # noqa: E501
                _, _, tcp_rej = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, torch.repeat_interleave(rt, n_particles), base_kin, {k: arr[pr] for k, arr in pf_t.items()}, dev)  # noqa: E501
                tcp_pf.view(v, n_particles)[rt] = tcp_rej.view(int(rows.shape[0]), n_particles)

            e_tcp_w = np.sum(tcp_pf.cpu().numpy().reshape(v, n_particles) * w_pf, axis=1)
            d_c, t_c, dr_c, m_c, early_ok = build_temporal_candidate_batch(d_mpc, t_mpc, dr_mpc, m_mpc, end_k, e_tcp_w)  # noqa: E501
            oar_nt = eval_l2_oars_vp(
                cohort, vp_c, torch.tensor(d_c.reshape(v * n_act, n_fx), device=dev),
                torch.tensor(t_c.reshape(v * n_act, n_fx), device=dev),
                torch.tensor(dr_c.reshape(v * n_act, n_fx), device=dev),
                torch.tensor(m_c.reshape(v * n_act, n_fx), device=dev),
                torch.repeat_interleave(case_t, n_act), dev, apply_inner_re=False,
            ).view(v, n_act, k_org)
            p_cp = (oar_nt.unsqueeze(2) > u_pred_t.view(1, 1, 1024, -1)).any(dim=3).to(torch.float64).mean(dim=2)  # noqa: E501
            oar_ok_t = (oar_nt <= oar_cap.unsqueeze(1)).all(dim=2)
            comp_ok_t = p_cp <= comp_cap.unsqueeze(1)
            feas_np = (oar_ok_t & comp_ok_t).cpu().numpy()
            sc_ok = np.ones((v, n_act), dtype=bool)
            ed_ok = np.ones((v, n_act), dtype=bool)
            for vi_f in range(v):
                pi = int(vp_c.case_idx[vi_f])
                for ai_f in range(n_act):
                    ok_t = is_temporal_schedule_feasible(
                        d_c[vi_f, ai_f], t_c[vi_f, ai_f], dr_c[vi_f, ai_f], m_c[vi_f, ai_f],
                        action_name=ACTION_SPECS[ai_f][0],
                    )
                    sc_ok[vi_f, ai_f] = ok_t
                    if cohort.site_id == "NSCLC" and bvol_np is not None and mld_np is not None and mhd_np is not None and mbd_np is not None:  # noqa: E501
                        ed_s = 0.12 * (mld_np[pi] * d_std_tot) + 0.08 * (mhd_np[pi] * d_std_tot) + f_std * (mbd_np[pi] * d_std_tot * bvol_np[pi] / JIN_BODY_VOLUME_CC)  # noqa: E501
                        ok_e, _, _ = check_l2_edic_ceiling(
                            int(np.sum(m_c[vi_f, ai_f])),
                            float(np.sum(d_c[vi_f, ai_f, m_c[vi_f, ai_f]])),
                            mld_np[pi], mhd_np[pi], mbd_np[pi], bvol_np[pi], ed_s,
                        )
                        ed_ok[vi_f, ai_f] = ok_e
                        if ok_t and not ok_e:
                            edic_rej += 1
            feas_np = feas_np & sc_ok & ed_ok

            # Top-K weighted particle look-ahead E[TCP] approximation per (vp, action); zero oracle.
            e_tcp = predict_remaining_horizon_etcp(
                d_c, t_c, dr_c, m_c, feas_np, e_tcp_w, pf_t, w_pf, base_kin, dev,
                m_pred=m_pred_lookahead,
            )
            aud_done = sum(int(a.get("n_decisions_audited", 0)) for a in trunc_audits)
            if aud_done < 256:
                sel_a = select_stratified_audit_indices(feas_np, vp_c.case_idx, min(aud_per_slot, 256 - aud_done), np.random.default_rng(seed + 31415 + i0 + w_i * 97))  # noqa: E501
                if sel_a.size > 0:
                    aud_anat_seen.update(int(vp_c.case_idx[int(x)]) for x in sel_a.tolist())
                    pf_sub = {k: torch.cat([arr[int(x) * n_particles : (int(x) + 1) * n_particles] for x in sel_a.tolist()]) for k, arr in pf_t.items()}  # noqa: E501
                    trunc_audits.append(audit_top_k_lookahead_truncation(d_c[sel_a], t_c[sel_a], dr_c[sel_a], m_c[sel_a], e_tcp_w[sel_a], pf_sub, w_pf[sel_a], base_kin, dev, eval_mask=feas_np[sel_a], m_pred=m_pred_lookahead, anatomy_ids=vp_c.case_idx[sel_a]))  # noqa: E501
            best_a, fb_used = select_safe_action_l2_with_edic(
                feas_np, e_tcp, p_cp.cpu().numpy(), comp_std_g.cpu().numpy(), early_ok,
                sched_feas=sc_ok, ed_ok=ed_ok, oar_ok=oar_ok_t.cpu().numpy(),
                comp_ok=comp_ok_t.cpu().numpy(), telemetry_out=tel_w,
            )
            fb_cnt += int(np.sum(fb_used))
            vp_no_safe_any[i0:i1] |= fb_used
            tot_dec += v
            for vi in range(v):
                ch_a = int(best_a[vi])
                act_counts[ACTION_SPECS[ch_a][0]] += 1
                d_mpc[vi], t_mpc[vi], dr_mpc[vi], m_mpc[vi] = d_c[vi, ch_a], t_c[vi, ch_a], dr_c[vi, ch_a], m_c[vi, ch_a]  # noqa: E501

        for nm_arr, out_t, out_p, out_x, out_nt in (
            ((dp_s, tp_s, drp_s, mp_s), tcp_s_all, pp_s_all, tox_s_all, nt_s_all),
            ((d_base, t_base, dr_base, m_base), tcp_o_all, pp_o_all, tox_o_all, None),
            ((d_mpc, t_mpc, dr_mpc, m_mpc), tcp_m_all, pp_m_all, tox_m_all, nt_m_all),
        ):
            da = torch.tensor(nm_arr[0], device=dev).expand(v, -1) if nm_arr[0].shape[0] == 1 else torch.tensor(nm_arr[0], device=dev)  # noqa: E501
            ta = torch.tensor(nm_arr[1], device=dev).expand(v, -1) if nm_arr[1].shape[0] == 1 else torch.tensor(nm_arr[1], device=dev)  # noqa: E501
            dra = torch.tensor(nm_arr[2], device=dev).expand(v, -1) if nm_arr[2].shape[0] == 1 else torch.tensor(nm_arr[2], device=dev)  # noqa: E501
            ma = torch.tensor(nm_arr[3], device=dev).expand(v, -1) if nm_arr[3].shape[0] == 1 else torch.tensor(nm_arr[3], device=dev)  # noqa: E501
            _, _, tcp_r = _eval_ode_chunked(da, ta, dra, ma, vp_idx, base_kin, vp_t, dev)
            nt_r = eval_l2_oars_vp(cohort, vp_c, da, ta, dra, ma, case_t, dev, apply_inner_re=True)
            t_np, n_np = tcp_r.cpu().numpy(), nt_r.cpu().numpy()
            out_t[i0:i1], out_p[i0:i1], out_x[i0:i1] = t_np, t_np * np.prod(1.0 - n_np, axis=1), n_np > vp_c.u_tox  # noqa: E501
            if out_nt is not None:
                out_nt[i0:i1] = n_np
        d_deliv[i0:i1], t_deliv[i0:i1], dr_deliv[i0:i1], m_deliv[i0:i1] = d_mpc, t_mpc, dr_mpc, m_mpc  # noqa: E501

    sim = MpcSimulationResult(
        tcp_std=tcp_s_all, tcp_mpc=tcp_m_all, tcp_ol=tcp_o_all, p_plus_std=pp_s_all, p_plus_mpc=pp_m_all, p_plus_ol=pp_o_all,  # noqa: E501
        tox_std=tox_s_all, tox_mpc=tox_m_all, tox_ol=tox_o_all, d_delivered_mpc=d_deliv, ntcp_std=nt_s_all, ntcp_mpc=nt_m_all,  # noqa: E501
        t_delivered_mpc=t_deliv, dr_delivered_mpc=dr_deliv, m_delivered_mpc=m_deliv,
    )
    ed_sum = summarize_l2_edic_outcomes(cohort, vp, d_deliv, m_deliv, d_std_tot, f_std)
    stress_aud = compute_adverse_oar_susceptibility_stress_audit(vp, sim, vp_no_safe_any)
    fb_keys = (
        "fallback_comp_cap_unmet_count", "fallback_comp_cap_pass_count",
        "fallback_oar_pass_count", "fallback_edic_pass_count", "fallback_sched_pass_count",
        "fallback_nonworsening_vs_baseline_count", "true_residual_worsening_or_edic_breach_count",
    )
    fb_tel: dict[str, int | float] = {k: int(tel_w.get(k, 0)) for k in fb_keys}
    fb_tel["fallback_comp_cap_unmet_rate"] = round(int(fb_tel["fallback_comp_cap_unmet_count"]) / max(tot_dec, 1), 6)  # noqa: E501
    br_cnt = int(tel_w.get("residual_guard_breach_count", 0))
    return L2MpcTelemetry(
        sim=sim, vp=vp, edic_guard_reject_count=edic_rej, no_safe_action_count=fb_cnt, total_decision_points=tot_dec,  # noqa: E501
        no_safe_action_rate=fb_cnt / max(tot_dec, 1), residual_guard_breach_count=br_cnt, residual_guard_breach_rate=br_cnt / max(tot_dec, 1),  # noqa: E501
        edic_residual_breach_count=int(tel_w.get("edic_residual_breach_count", 0)), edic_no_safe_halt_count=int(tel_w.get("edic_no_safe_halt_count", 0)),  # noqa: E501
        no_sched_feas_halt_count=int(tel_w.get("no_sched_feas_halt_count", 0)), no_safe_non_worsening_deesc_count=int(tel_w.get("no_safe_non_worsening_deesc_count", 0)),  # noqa: E501
        n_all_fail_oar_cap=int(tel_w.get("n_all_fail_oar_cap", 0)), n_all_fail_comp_guard=int(tel_w.get("n_all_fail_comp_guard", 0)),  # noqa: E501
        n_all_fail_sched_feas=int(tel_w.get("n_all_fail_sched_feas", 0)), n_all_fail_edic_guard=int(tel_w.get("n_all_fail_edic_guard", 0)),  # noqa: E501
        edic_std_median_gy=ed_sum["edic_std_median_gy"], edic_mpc_median_gy=ed_sum["edic_mpc_median_gy"],  # noqa: E501
        pct_edic_std_gt_4gy=ed_sum["pct_edic_std_gt_4gy"], pct_edic_mpc_gt_4gy=ed_sum["pct_edic_mpc_gt_4gy"],  # noqa: E501
        d_blood_std_median_gy=ed_sum["d_blood_std_median_gy"], d_blood_mpc_median_gy=ed_sum["d_blood_mpc_median_gy"],  # noqa: E501
        action_counts=act_counts, lookahead_truncation_audit=merge_lookahead_audits(trunc_audits, unique_anatomies_total=len(aud_anat_seen)),  # noqa: E501
        adverse_oar_susceptibility_stress_audit=stress_aud, fallback_constraint_telemetry=fb_tel,
    )
