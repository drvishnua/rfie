"""Level 2 physics core: active dose rate, CT-grounded Jin ITDV EDIC, & 24h-anchored G2/M ODE.

Strictly delegates base tumour ODE and OAR NTCP math to single-owner modules under
src/rfie/physics/ without duplicating core radiobiology equations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from rfie.level2.l2_cohorts import L2Cohort
from rfie.physics.cell_cycle_extension import (
    compute_brenner_resensitization,
    simulate_cell_cycle_sync,
)
from rfie.physics.immune_extension import blood_fraction_factor, classify_immunogenic_window
from rfie.physics.ntcp_cuda import (
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
)
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda

JIN_BODY_VOLUME_CC: float = 61800.0
EDIC_G4_THRESHOLD_GY: float = 4.0
EDIC_RTOG0617_GY: float = 4.7


@dataclass(frozen=True)
class L2ImmuneSummary:
    """CT-grounded Jin et al. EDIC, blood-pool exposure, and Vanpouille-Box window metrics."""

    f_blood_n: float
    r_blood_vs_std: float
    immune_exposure_scalar: float
    edic_itdv_median_gy: float | None
    edic_itdv_p90_gy: float | None
    edic_scan_mbd_median_gy: float | None
    pct_edic_gt_4gy: float | None
    pct_edic_gt_47gy: float | None
    d_blood_itdv_median_gy: float | None
    n_fx_6_10gy: int
    n_fx_gt_12gy: int
    immunogenic_window: str


@dataclass(frozen=True)
class L2BatchEval:
    """Batched GPU evaluation outputs for B schedules across a Level 2 cohort."""

    tcp_eot: Tensor              # [B]
    log10_n_surv: Tensor         # [B]
    max_oar_ntcp: Tensor         # [B] worst-case across patients & OARs
    mean_oar_ntcp: Tensor        # [B] mean-over-patients worst-OAR NTCP
    oar_ntcp_by_organ: dict[str, Tensor]  # oid -> [B] cohort worst-case
    p_plus_indep: Tensor         # [B] mean over cohort patients
    ott_days: Tensor             # [B]
    immune_exposure: Tensor      # [B] EDIC_itdv med (NSCLC), D_blood med (Pros), R_blood (HN/GBM)
    feasible_oar: Tensor         # [B] bool (worst-case across cohort <= tau_O)
    binding_oar_idx: Tensor      # [B] int64 index into cohort.oar_specs
    cohort_p50_max_oar_ntcp: Tensor  # [B] median-over-patients worst-OAR NTCP
    pct_patients_oar_feasible: Tensor  # [B] % of patients meeting all OAR tau_O


def compute_l2_immune_metrics(
    d_active_gy: np.ndarray,
    cohort: L2Cohort,
) -> L2ImmuneSummary:
    """Compute exact CT-grounded Jin et al. ITDV/61800 EDIC & blood-pool metrics."""
    d_pos = np.asarray(d_active_gy, dtype=np.float64)
    d_pos = d_pos[d_pos > 0.0]
    n_fx = int(d_pos.size)
    d_tot = float(np.sum(d_pos))
    f_b = blood_fraction_factor(n_fx)
    f_std = blood_fraction_factor(cohort.n_std)
    d_std_tot = cohort.n_std * cohort.d_std_gy
    r_blood = (f_b * d_tot) / max(f_std * d_std_tot, 1e-12)
    n_6_10, _, n_gt12, _, win = classify_immunogenic_window(d_pos)

    if (
        cohort.site_id == "NSCLC"
        and cohort.body_volume_cc is not None
        and cohort.mbd_ratio is not None
        and cohort.mld_ratio is not None
        and cohort.mhd_ratio is not None
    ):
        bvol = cohort.body_volume_cc.detach().cpu().numpy()
        mbd = cohort.mbd_ratio.detach().cpu().numpy() * d_tot
        mld = cohort.mld_ratio.detach().cpu().numpy() * d_tot
        mhd = cohort.mhd_ratio.detach().cpu().numpy() * d_tot
        itdv = mbd * bvol
        edic_itdv = 0.12 * mld + 0.08 * mhd + f_b * (itdv / JIN_BODY_VOLUME_CC)
        edic_mbd = 0.12 * mld + 0.08 * mhd + f_b * mbd
        med_itdv = float(np.median(edic_itdv))
        return L2ImmuneSummary(
            f_blood_n=f_b, r_blood_vs_std=r_blood, immune_exposure_scalar=med_itdv,
            edic_itdv_median_gy=med_itdv,
            edic_itdv_p90_gy=float(np.percentile(edic_itdv, 90.0)),
            edic_scan_mbd_median_gy=float(np.median(edic_mbd)),
            pct_edic_gt_4gy=100.0 * float(np.mean(edic_itdv > EDIC_G4_THRESHOLD_GY)),
            pct_edic_gt_47gy=100.0 * float(np.mean(edic_itdv > EDIC_RTOG0617_GY)),
            d_blood_itdv_median_gy=None,
            n_fx_6_10gy=n_6_10, n_fx_gt_12gy=n_gt12, immunogenic_window=win,
        )

    if (
        cohort.site_id == "PROSTATE"
        and cohort.body_volume_cc is not None
        and cohort.mbd_ratio is not None
    ):
        bvol = cohort.body_volume_cc.detach().cpu().numpy()
        mbd = cohort.mbd_ratio.detach().cpu().numpy() * d_tot
        d_bld = f_b * ((mbd * bvol) / JIN_BODY_VOLUME_CC)
        d_bld_std = f_std * (((cohort.mbd_ratio.detach().cpu().numpy() * d_std_tot) * bvol) / JIN_BODY_VOLUME_CC)  # noqa: E501
        med_db = float(np.median(d_bld))
        rb_itdv = med_db / max(float(np.median(d_bld_std)), 1e-12)
        return L2ImmuneSummary(
            f_blood_n=f_b, r_blood_vs_std=rb_itdv, immune_exposure_scalar=med_db,
            edic_itdv_median_gy=None, edic_itdv_p90_gy=None, edic_scan_mbd_median_gy=None,
            pct_edic_gt_4gy=None, pct_edic_gt_47gy=None,
            d_blood_itdv_median_gy=med_db,
            n_fx_6_10gy=n_6_10, n_fx_gt_12gy=n_gt12, immunogenic_window=win,
        )

    return L2ImmuneSummary(
        f_blood_n=f_b, r_blood_vs_std=r_blood, immune_exposure_scalar=r_blood,
        edic_itdv_median_gy=None, edic_itdv_p90_gy=None, edic_scan_mbd_median_gy=None,
        pct_edic_gt_4gy=None, pct_edic_gt_47gy=None, d_blood_itdv_median_gy=None,
        n_fx_6_10gy=n_6_10, n_fx_gt_12gy=n_gt12, immunogenic_window=win,
    )


def _immune_exposure_vector(d_tot: Tensor, n_act: Tensor, cohort: L2Cohort) -> Tensor:
    """Vectorized GPU cohort-median Immune_Exposure aligned exactly with compute_l2_immune_metrics."""  # noqa: E501
    f_b = torch.where(
        n_act > 0.0,
        0.45 + 0.35 * 0.85 * torch.sqrt(torch.clamp(n_act, min=0.0) / 45.0),
        torch.zeros_like(n_act),
    )
    if (
        cohort.site_id == "NSCLC"
        and cohort.body_volume_cc is not None
        and cohort.mbd_ratio is not None
        and cohort.mld_ratio is not None
        and cohort.mhd_ratio is not None
    ):
        # [B, N]
        itdv_fac = (cohort.mbd_ratio * cohort.body_volume_cc) / JIN_BODY_VOLUME_CC  # [N]
        edic = (
            d_tot.unsqueeze(1) * (0.12 * cohort.mld_ratio + 0.08 * cohort.mhd_ratio).unsqueeze(0)
            + (f_b * d_tot).unsqueeze(1) * itdv_fac.unsqueeze(0)
        )
        return torch.quantile(edic, 0.5, dim=1)
    if (
        cohort.site_id == "PROSTATE"
        and cohort.body_volume_cc is not None
        and cohort.mbd_ratio is not None
    ):
        itdv_fac = (cohort.mbd_ratio * cohort.body_volume_cc) / JIN_BODY_VOLUME_CC
        d_bld = (f_b * d_tot).unsqueeze(1) * itdv_fac.unsqueeze(0)
        return torch.quantile(d_bld, 0.5, dim=1)
    f_std = blood_fraction_factor(cohort.n_std)
    d_std_tot = cohort.n_std * cohort.d_std_gy
    return (f_b * d_tot) / max(f_std * d_std_tot, 1e-12)


def evaluate_l2_batch(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    mask: Tensor,
    cohort: L2Cohort,
) -> L2BatchEval:
    """Vectorized single-owner GPU evaluation of B schedules on a non-pooled Level 2 cohort."""
    b_sz = d_gy.shape[0]
    m_f = mask.to(dtype=d_gy.dtype)
    d_clean = torch.where(mask, d_gy, torch.zeros_like(d_gy))
    d_tot = torch.sum(d_clean, dim=1)  # [B]
    n_act = torch.sum(m_f, dim=1)      # [B]

    ode = simulate_tumor_ode_fused_cuda(
        d_gy, t_start_h, dose_rate_gy_h, cohort.kinetics, mask=mask
    )
    tcp = ode.tcp_eot
    log10_ns = torch.log10(torch.clamp(ode.n_surv, min=1e-300))

    # OTT in days (first active start to last active end)
    tau = torch.where(mask, d_clean / torch.clamp(dose_rate_gy_h, min=1e-6), torch.zeros_like(d_gy))
    t_end = t_start_h + tau
    big = torch.full_like(t_start_h, 1e18)
    neg_big = torch.full_like(t_end, -1e18)
    t_min = torch.where(mask, t_start_h, big).amin(dim=1)
    t_max = torch.where(mask, t_end, neg_big).amax(dim=1)
    ott_days = torch.where(n_act > 0.0, torch.clamp(t_max - t_min, min=0.0) / 24.0, torch.zeros_like(d_tot))  # noqa: E501

    ntcp_by_org: dict[str, Tensor] = {}
    surv_prod = torch.ones((b_sz, cohort.n_patients), dtype=d_gy.dtype, device=d_gy.device)
    feas = torch.ones((b_sz,), dtype=torch.bool, device=d_gy.device)
    pat_feas = torch.ones((b_sz, cohort.n_patients), dtype=torch.bool, device=d_gy.device)
    pat_max_oar = torch.zeros((b_sz, cohort.n_patients), dtype=d_gy.dtype, device=d_gy.device)
    ratio_stack: list[Tensor] = []

    for sp in cohort.oar_specs:
        if sp.model_family == "LKB":
            rep = markov_lea_catcheside_cuda(d_gy, t_start_h, dose_rate_gy_h, sp.t_half_o_h, mask)
            s_t = cohort.s_bins[sp.organ_id].unsqueeze(0)  # [1, N, 20]
            v_t = cohort.v_bins[sp.organ_id].unsqueeze(0)
            nt_bn, _, _ = eval_lkb_from_qeff_cuda(
                d_tot.view(b_sz, 1, 1), rep.q_eff_total.view(b_sz, 1),
                s_t, v_t, float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
                float(sp.n_val or 1.0), float(sp.rho_o_gy),
            )
            if nt_bn.ndim == 1:
                nt_bn = nt_bn.unsqueeze(1)
        elif sp.organ_id == "swallowing_spcm_sgl":
            assert cohort.spcm_s is not None and cohort.spcm_v is not None
            assert cohort.sgl_s is not None and cohort.sgl_v is not None
            nt_1d = eval_christianen_logistic_cuda(
                d_gy, cohort.spcm_s, cohort.spcm_v, cohort.sgl_s, cohort.sgl_v, mask,
                eqd2_mode=False,
                intercept=float(sp.logistic_intercept or -6.09),
                beta_spcm=float(sp.logistic_beta1 or 0.057),
                beta_sgl=float(sp.logistic_beta2 or 0.037),
            )
            nt_bn = nt_1d.unsqueeze(1).expand(b_sz, cohort.n_patients)
        else:
            s_h = cohort.s_bins[sp.organ_id]  # [N, 20]
            v_h = cohort.v_bins[sp.organ_id]
            nt_bn = eval_huang_logistic_cuda(
                d_gy.unsqueeze(1).expand(b_sz, cohort.n_patients, d_gy.shape[1]).reshape(-1, d_gy.shape[1]),  # noqa: E501
                s_h.unsqueeze(0).expand(b_sz, -1, -1).reshape(-1, 20),
                v_h.unsqueeze(0).expand(b_sz, -1, -1).reshape(-1, 20),
                mask.unsqueeze(1).expand(b_sz, cohort.n_patients, d_gy.shape[1]).reshape(-1, d_gy.shape[1]),  # noqa: E501
                con_chemo=1.0,
                intercept=float(sp.logistic_intercept or -3.13),
                beta_med=float(sp.logistic_beta1 or 0.0688),
                beta_chemo=float(sp.logistic_beta2 or 1.50),
            ).reshape(b_sz, cohort.n_patients)

        org_max = nt_bn.amax(dim=1)
        ntcp_by_org[sp.organ_id] = org_max
        feas = feas & (org_max <= sp.tau)
        pat_feas = pat_feas & (nt_bn <= sp.tau)
        pat_max_oar = torch.maximum(pat_max_oar, nt_bn)
        ratio_stack.append(org_max / max(sp.tau, 1e-12))
        surv_prod = surv_prod * (1.0 - nt_bn)

    all_max_stack = torch.stack([ntcp_by_org[s.organ_id] for s in cohort.oar_specs], dim=1)
    max_oar = all_max_stack.amax(dim=1)
    mean_oar = pat_max_oar.mean(dim=1)
    binding_idx = torch.stack(ratio_stack, dim=1).argmax(dim=1)
    p_plus = tcp * surv_prod.mean(dim=1)
    p50_oar = torch.quantile(pat_max_oar, 0.5, dim=1)
    pct_pat_feas = 100.0 * pat_feas.to(dtype=d_gy.dtype).mean(dim=1)
    imm_vec = _immune_exposure_vector(d_tot, n_act, cohort)
    return L2BatchEval(
        tcp_eot=tcp, log10_n_surv=log10_ns, max_oar_ntcp=max_oar, mean_oar_ntcp=mean_oar,
        oar_ntcp_by_organ=ntcp_by_org, p_plus_indep=p_plus, ott_days=ott_days,
        immune_exposure=imm_vec, feasible_oar=feas, binding_oar_idx=binding_idx,
        cohort_p50_max_oar_ntcp=p50_oar, pct_patients_oar_feasible=pct_pat_feas,
    )


def eval_g2m_anchored_batch(
    d_gy_np: np.ndarray,
    t_start_h_np: np.ndarray,
    dr_gy_h_np: np.ndarray,
    mask_np: np.ndarray,
    tcp_base_np: np.ndarray,
    *,
    alpha: float,
    beta: float,
    t_k_h: float,
    t_eff_h: float,
    b_arrest: float = 1.8,
    log10_n_surv_base_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 24h-anchored 3-compartment G2/M ODE and Brenner (1995) across B schedules."""
    b_sz = d_gy_np.shape[0]
    tcp_g2m = np.empty(b_sz, dtype=np.float64)
    d_kill = np.empty(b_sz, dtype=np.float64)
    pk_g2m = np.empty(b_sz, dtype=np.float64)
    tcp_br = np.empty(b_sz, dtype=np.float64)
    for b in range(b_sz):
        mk = mask_np[b].astype(bool)
        if not np.any(mk):
            tcp_g2m[b], d_kill[b], pk_g2m[b], tcp_br[b] = 0.0, 0.0, 0.15, 0.0
            continue
        db, tb, drb = d_gy_np[b, mk], t_start_h_np[b, mk], dr_gy_h_np[b, mk]
        tb_val = float(tcp_base_np[b])
        lns_b = (
            float(log10_n_surv_base_np[b]) * math.log(10.0)
            if log10_n_surv_base_np is not None and math.isfinite(float(log10_n_surv_base_np[b]))
            else None
        )
        cc = simulate_cell_cycle_sync(
            db, tb, drb, alpha=alpha, beta=beta, t_cycle_h=24.0,
            b_arrest=b_arrest, tau_block_h=8.0, t_k_h=t_k_h, t_eff_h=t_eff_h,
            baseline_tcp_eot=tb_val if (lns_b is None and 0.0 < tb_val < 1.0) else None,
            baseline_log_nsurv=lns_b,
        )
        br = compute_brenner_resensitization(
            db, tb, drb, alpha=alpha, beta=beta, t_k_h=t_k_h, t_eff_h=t_eff_h,
            baseline_tcp_eot=tb_val if (lns_b is None and 0.0 < tb_val < 1.0) else None,
            baseline_log_nsurv=lns_b,
        )
        tcp_g2m[b] = cc.tcp_eot_sync
        d_kill[b] = cc.delta_log_kill_vs_24h
        pk_g2m[b] = cc.peak_g2m_fraction
        tcp_br[b] = br.tcp_eot_brenner
    return tcp_g2m, d_kill, pk_g2m, tcp_br
