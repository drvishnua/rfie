"""Vectorized GPU particle-filter causal adaptive MPC controller (Phase 4B H4)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from rfie.calibration.bayesian_models import sample_site_posterior_draws
from rfie.physics.ntcp_cuda import (
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_tier_b_dvhs,
)
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.search.tier2_init import ScheduleGenome, pack_genomes_padded
from rfie.simulation.mpc_virtual_patients import PairedVirtualCohort

_MULTS: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15)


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


def _eval_oars_vp(
    vp: PairedVirtualCohort,
    d_t: Tensor,
    t_t: Tensor,
    dr_t: Tensor,
    m_t: Tensor,
    case_idx_t: Tensor,
    cohort: OpenKbpHnsccCohort | None,
    dev: torch.device,
    *,
    pop_override: dict[str, dict[str, Any]] | None = None,
    apply_inner_re: bool = True,
    guard_mode: bool = False,
) -> Tensor:
    """Evaluate [B, K_oars] NTCPs for paired VPs using single-owner physics kernels."""
    b_sz = int(d_t.shape[0])
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1, keepdim=True)
    q_cache: dict[float, Tensor] = {}
    tb_cache = None if vp.config_id == "1A_HNSCC_Pure" else {
        st: load_tier_b_dvhs(st) for st in ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
    }
    st_names = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
    out_cols: list[Tensor] = []

    for sp in vp.organ_specs:
        nm, oid = sp["name"], sp["organ_id"]
        pop = pop_override[nm] if pop_override else None
        th_val = float(pop["T_half_O_pop"]) if (pop and "T_half_O_pop" in pop) else float(sp["t_half_med_h"])  # noqa: E501
        if th_val not in q_cache:
            q_cache[th_val] = markov_lea_catcheside_cuda(
                d_t, t_t, dr_t, th_val, mask=m_t, _validated=True
            ).q_eff_total
        q_v = q_cache[th_val]

        if vp.config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid") and oid != "swallowing_spcm_sgl":
            assert cohort is not None
            s_o = cohort.s_by_oar[oid].to(dev)[case_idx_t]
            v_o = cohort.v_by_oar[oid].to(dev)[case_idx_t]
        elif oid != "swallowing_spcm_sgl":
            assert tb_cache is not None
            tb_k = str(sp["tb_key"])
            s_o = torch.stack([
                torch.tensor(tb_cache[st_names[int(c)]][tb_k]["s_Ok"], dtype=torch.float64, device=dev)  # noqa: E501
                for c in case_idx_t.cpu().tolist()
            ], dim=0)
            v_o = torch.stack([
                torch.tensor(tb_cache[st_names[int(c)]][tb_k]["v_Ok"], dtype=torch.float64, device=dev)  # noqa: E501
                for c in case_idx_t.cpu().tolist()
            ], dim=0)
        else:
            assert tb_cache is not None
            tb_m = tb_cache["Moderate_Sparing"]
            dys = eval_christianen_logistic_cuda(
                d_t,
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                m_t, eqd2_mode=False,
            )
            if apply_inner_re:
                l_re = torch.tensor(vp.inner_re[nm]["logit_re"], dtype=torch.float64, device=dev)
                dys = torch.sigmoid(torch.logit(torch.clamp(dys, 1e-9, 1.0 - 1e-9)) + l_re)
            elif guard_mode:
                dys = torch.sigmoid(torch.logit(torch.clamp(dys, 1e-9, 1.0 - 1e-9)) + 0.10)
            out_cols.append(dys)
            continue

        if sp["model_family"] == "LKB":
            td50 = float(pop["TD50_pop"]) if pop else float(sp["TD50"])
            m_v = float(pop["m_pop"]) if pop else float(sp["m"])
            n_v = float(pop["n_pop"]) if pop else float(sp["n"])
            if apply_inner_re:
                td_t = torch.tensor(td50 * vp.inner_re[nm]["td50_mult"], dtype=torch.float64, device=dev)  # noqa: E501
            elif guard_mode:
                td_t = torch.full((b_sz,), td50 * math.exp(-0.08 * 0.5), dtype=torch.float64, device=dev)  # noqa: E501
            else:
                td_t = torch.full((b_sz,), td50, dtype=torch.float64, device=dev)
            nt, _, _ = eval_lkb_from_qeff_cuda(d_tot, q_v, s_o, v_o, td_t, m_v, n_v, float(sp["rho_O"]))  # noqa: E501
        else:
            nt = eval_huang_logistic_cuda(d_t, s_o, v_o, mask=m_t)
            if apply_inner_re:
                l_re = torch.tensor(vp.inner_re[nm]["logit_re"], dtype=torch.float64, device=dev)
                nt = torch.sigmoid(torch.logit(torch.clamp(nt, 1e-9, 1.0 - 1e-9)) + l_re)
            elif guard_mode:
                nt = torch.sigmoid(torch.logit(torch.clamp(nt, 1e-9, 1.0 - 1e-9)) + 0.10)
        out_cols.append(nt)
    return torch.stack(out_cols, dim=1)


def _eval_ode_chunked(
    d_t: Tensor,
    t_t: Tensor,
    dr_t: Tensor,
    m_t: Tensor,
    sched_idx: Tensor,
    base_kin: Any,
    kin: dict[str, Tensor],
    dev: torch.device,
    chunk_size: int = 65536,
) -> tuple[Tensor, Tensor]:
    """Run batched-param CUDA ODE in safe VRAM chunks, returning (v_true, tcp_eot)."""
    total = int(sched_idx.shape[0])
    v_out = torch.empty(total, dtype=torch.float64, device=dev)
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
        tcp_out[s0:s1] = ode.tcp_eot
    return v_out, tcp_out


def _systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized systematic resampling over [V, N_p] particle weights."""
    v, n_p = w.shape
    cdf = np.cumsum(w, axis=1)
    cdf[:, -1] = 1.0
    u0 = rng.random((v, 1)) / n_p
    u = u0 + np.arange(n_p, dtype=np.float64)[None, :] / n_p
    idx = np.zeros((v, n_p), dtype=np.int64)
    for i in range(v):
        idx[i] = np.searchsorted(cdf[i], u[i], side="right").clip(0, n_p - 1)
    return idx


@torch.inference_mode()
def run_mpc_simulation(
    vp: PairedVirtualCohort,
    g_std: ScheduleGenome,
    g_ol: ScheduleGenome,
    posterior_draws: np.ndarray,
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    n_particles: int = 256,
    sigma_obs: float = 0.12,
    seed: int = 202699,
    device: torch.device | None = None,
) -> MpcSimulationResult:
    """Run causal GPU particle-filter MPC vs paired S_std and Open-Loop comparators."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    v = vp.v_patients
    base_kin = load_site_kinetics_dict()[vp.site_id]
    rng = np.random.default_rng(seed)

    # Particle prior cloud [V * N_p] independent of true VP latent kinetics.
    pf_np = sample_site_posterior_draws(vp.site_id, posterior_draws, seed=seed + 7, n_draws=v * n_particles)  # noqa: E501
    pf_t = {k: torch.tensor(val, dtype=torch.float64, device=dev) for k, val in pf_np.items()}
    vp_t = {k: torch.tensor(val, dtype=torch.float64, device=dev) for k, val in vp.kinetics.items()}
    log_w = np.full((v, n_particles), -math.log(n_particles), dtype=np.float64)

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

    # Causal baseline S_std risk under population MLE + Level 2 guard (zero true Z_pat leakage).
    dp_s, tp_s, drp_s, mp_s = pack_genomes_padded([g_std])
    nt_std_guard = _eval_oars_vp(
        vp,
        torch.tensor(dp_s, dtype=torch.float64, device=dev).expand(v, -1),
        torch.tensor(tp_s, dtype=torch.float64, device=dev).expand(v, -1),
        torch.tensor(drp_s, dtype=torch.float64, device=dev).expand(v, -1),
        torch.tensor(mp_s, dtype=torch.bool, device=dev).expand(v, -1),
        case_t, cohort, dev, apply_inner_re=False, guard_mode=True,
    )
    comp_std_guard = 1.0 - (1.0 - nt_std_guard).prod(dim=1)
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

        v_true_w, _ = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, vp_idx, base_kin, vp_t, dev)
        v_obs_w = v_true_w.cpu().numpy() * vp.obs_noise[:, min(w_i, 11)]

        v_pf_w, _ = _eval_ode_chunked(d_pre, t_pre, dr_pre, m_pre, pf_sched_idx, base_kin, pf_t, dev)  # noqa: E501
        v_pf_np = v_pf_w.cpu().numpy().reshape(v, n_particles)
        ll = -0.5 * ((np.log(np.maximum(v_pf_np, 1e-12)) - np.log(np.maximum(v_obs_w[:, None], 1e-12))) / sigma_obs) ** 2  # noqa: E501
        log_w = log_w + ll
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w_pf = np.exp(log_w)
        w_pf /= np.sum(w_pf, axis=1, keepdims=True)

        ess_pf = 1.0 / np.sum(w_pf ** 2, axis=1)
        need_res = ess_pf < (0.5 * n_particles)
        if np.any(need_res):
            r_idx = _systematic_resample(w_pf[need_res], rng)
            rows = np.where(need_res)[0]
            for arr_t in pf_t.values():
                arr2 = arr_t.view(v, n_particles)
                arr2[rows] = torch.gather(arr2[rows], 1, torch.tensor(r_idx, device=dev))
            log_w[rows] = -math.log(n_particles)
            w_pf[rows] = 1.0 / n_particles

        # Evaluate 7 discrete remaining-horizon actions on top-8 weighted particles.
        k_mpc = min(8, n_particles)
        top_idx = np.argsort(-w_pf, axis=1)[:, :k_mpc]
        n_act = len(_MULTS)
        d_cands = np.repeat(d_mpc[:, None, :], n_act, axis=1)
        for a_i, mult in enumerate(_MULTS):
            scaled = np.round((d_mpc[:, end_k:] * mult) / 0.25) * 0.25
            d_cands[:, a_i, end_k:] = np.clip(scaled, 0.50, 8.00)

        d_flat = torch.tensor(d_cands.reshape(v * n_act, n_fx), dtype=torch.float64, device=dev)
        t_flat = torch.tensor(np.repeat(t_mpc, n_act, axis=0), dtype=torch.float64, device=dev)
        dr_flat = torch.tensor(np.repeat(dr_mpc, n_act, axis=0), dtype=torch.float64, device=dev)
        m_flat = torch.tensor(np.repeat(m_mpc, n_act, axis=0), dtype=torch.bool, device=dev)
        c_flat = torch.repeat_interleave(case_t, n_act)

        oar_nt = _eval_oars_vp(
            vp, d_flat, t_flat, dr_flat, m_flat, c_flat, cohort, dev,
            apply_inner_re=False, guard_mode=True,
        ).view(v, n_act, len(vp.organ_specs))
        p_comp_pred = 1.0 - (1.0 - oar_nt).prod(dim=2)
        feas_act = (oar_nt <= oar_cap_per_vp.unsqueeze(1)).all(dim=2) & (p_comp_pred <= comp_cap.unsqueeze(1))  # noqa: E501
        surv_prod = 1.0 - p_comp_pred

        # Evaluate TCP_EoT across [V * n_act * k_mpc] using selected particles.
        top_t = torch.tensor(top_idx, dtype=torch.long, device=dev)
        sel_flat = (vp_idx.unsqueeze(1) * n_particles + top_t).unsqueeze(1).expand(v, n_act, k_mpc).reshape(-1)  # noqa: E501
        act_sched = torch.repeat_interleave(torch.arange(v * n_act, device=dev), k_mpc)
        pf_sub = {k: arr[sel_flat] for k, arr in pf_t.items()}
        _, tcp_sub = _eval_ode_chunked(d_flat, t_flat, dr_flat, m_flat, act_sched, base_kin, pf_sub, dev)  # noqa: E501
        w_sub = torch.tensor(
            np.take_along_axis(w_pf, top_idx, axis=1), dtype=torch.float64, device=dev
        )
        w_sub = w_sub / torch.clamp(w_sub.sum(dim=1, keepdim=True), min=1e-12)
        e_tcp = (tcp_sub.view(v, n_act, k_mpc) * w_sub.unsqueeze(1)).sum(dim=2)
        score = torch.where(feas_act, e_tcp * surv_prod, torch.full_like(e_tcp, -1.0))
        best_a = torch.argmax(score, dim=1).cpu().numpy()
        # Fallback to lowest composite-risk action if all actions exceed cap.
        none_ok = (~feas_act.any(dim=1)).cpu().numpy()
        if np.any(none_ok):
            min_risk_a = torch.argmin(p_comp_pred, dim=1).cpu().numpy()
            best_a[none_ok] = min_risk_a[none_ok]
        d_mpc[:, end_k:] = d_cands[np.arange(v), best_a, end_k:]

    # Final true VP evaluation for S_std, MPC, and Open-Loop.
    def _eval_arm(g: ScheduleGenome | None, d_ovr: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # noqa: E501
        if d_ovr is not None:
            d_a = torch.tensor(d_ovr, dtype=torch.float64, device=dev)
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
        _, tcp_t = _eval_ode_chunked(d_a, t_a, dr_a, m_a, vp_idx, base_kin, vp_t, dev)
        nt_t = _eval_oars_vp(vp, d_a, t_a, dr_a, m_a, case_t, cohort, dev, apply_inner_re=True)
        tcp_np = tcp_t.cpu().numpy()
        nt_np = nt_t.cpu().numpy()
        p_plus = tcp_np * np.prod(1.0 - nt_np, axis=1)
        tox = nt_np > vp.u_tox
        return tcp_np, p_plus, tox

    tcp_s, pp_s, tox_s = _eval_arm(g_std)
    tcp_m, pp_m, tox_m = _eval_arm(None, d_ovr=d_mpc)
    tcp_o, pp_o, tox_o = _eval_arm(g_ol)
    return MpcSimulationResult(
        tcp_std=tcp_s, tcp_mpc=tcp_m, tcp_ol=tcp_o,
        p_plus_std=pp_s, p_plus_mpc=pp_m, p_plus_ol=pp_o,
        tox_std=tox_s, tox_mpc=tox_m, tox_ol=tox_o,
        d_delivered_mpc=d_mpc,
    )
