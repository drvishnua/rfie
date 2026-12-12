"""Factorized GPU evaluator for Tier 2 NSGA-III & MAP-Elites across 6 non-pooled configs."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from rfie.physics import (
    CONFIG_SITE_MAP,
    OarModelSpec,
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    load_tier_b_dvhs,
    markov_lea_catcheside_cuda,
)
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda
from rfie.search.arm0_and_lens2 import (
    _OPENKBP_OARS,
    OpenKbpHnsccCohort,
    compute_s_std_n31_n47_indices,
)

_TIER_B_MAP: dict[str, list[tuple[str, str]]] = {
    "2A_NSCLC_Belderbos_RT": [
        ("normal_lungs", "NSCLC_normal_lungs"),
        ("esophagus_acute_rt_alone_belderbos2005", "NSCLC_esophagus_acute"),
        ("pericardium", "NSCLC_pericardium"),
        ("spinal_cord", "NSCLC_spinal_cord"),
    ],
    "2B_NSCLC_Huang_CRT": [
        ("normal_lungs", "NSCLC_normal_lungs"),
        ("esophagus_acute_crt_huang2012", "NSCLC_esophagus_acute"),
        ("pericardium", "NSCLC_pericardium"),
        ("spinal_cord", "NSCLC_spinal_cord"),
    ],
    "3_PROSTATE": [
        ("rectum", "PROSTATE_rectum"),
        ("urinary_bladder", "PROSTATE_urinary_bladder"),
        ("femoral_head_worst", "PROSTATE_femoral_head_worst"),
    ],
    "4_GBM": [
        ("normal_brain", "GBM_normal_brain"),
        ("brainstem", "GBM_brainstem"),
        ("optic_pathway", "GBM_optic_pathway"),
    ],
}


def _lkb_ntcp(
    d_tot: Tensor, q_eff: Tensor, s_mat: Tensor, v_mat: Tensor, sp: OarModelSpec
) -> tuple[Tensor, Tensor]:
    assert sp.td50_gy and sp.m_val and sp.n_val
    ntcp, _, eqd2 = eval_lkb_from_qeff_cuda(
        d_tot, q_eff, s_mat, v_mat, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy
    )
    return ntcp, eqd2


class ConfigGpuContext:
    """Cached GPU tensors and specs for fast batched evaluation of one config."""

    def __init__(
        self, config_id: str, cohort: OpenKbpHnsccCohort | None, dev: torch.device
    ) -> None:
        self.config_id = config_id
        self.site_id = CONFIG_SITE_MAP[config_id]
        self.dev = dev
        self.kin = load_site_kinetics_dict()[self.site_id]
        self.specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
        self.is_hnscc = config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid")
        if self.is_hnscc:
            assert cohort is not None
            self.idx31, self.idx47 = compute_s_std_n31_n47_indices(cohort, self.specs, dev)
            self.s_oars = {o: cohort.s_by_oar[o].to(dev) for o in _OPENKBP_OARS}
            self.v_oars = {o: cohort.v_by_oar[o].to(dev) for o in _OPENKBP_OARS}
            tb = load_tier_b_dvhs("Moderate_Sparing")
            self.s_spcm = torch.tensor(
                tb["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64, device=dev
            )
            self.v_spcm = torch.tensor(
                tb["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64, device=dev
            )
            self.s_sgl = torch.tensor(
                tb["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64, device=dev
            )
            self.v_sgl = torch.tensor(
                tb["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64, device=dev
            )
        else:
            tb = load_tier_b_dvhs("Moderate_Sparing")
            self.tb_s: dict[str, Tensor] = {}
            self.tb_v: dict[str, Tensor] = {}
            for oid, tb_k in _TIER_B_MAP[config_id]:
                self.tb_s[oid] = torch.tensor(tb[tb_k]["s_Ok"], dtype=torch.float64, device=dev)
                self.tb_v[oid] = torch.tensor(tb[tb_k]["v_Ok"], dtype=torch.float64, device=dev)


@torch.inference_mode()
def evaluate_batch_for_config(
    ctx: ConfigGpuContext,
    d_pad: np.ndarray,
    t_pad: np.ndarray,
    dr_pad: np.ndarray,
    mask_pad: np.ndarray,
) -> dict[str, Any]:
    """Evaluate [B, 45] schedules on GPU returning objectives, CV, and metrics."""
    dt = torch.float64
    d_t = torch.tensor(d_pad, dtype=dt, device=ctx.dev)
    t_t = torch.tensor(t_pad, dtype=dt, device=ctx.dev)
    dr_t = torch.tensor(dr_pad, dtype=dt, device=ctx.dev)
    m_t = torch.tensor(mask_pad, dtype=torch.bool, device=ctx.dev)

    ode = simulate_tumor_ode_fused_cuda(d_t, t_t, dr_t, ctx.kin, mask=m_t, dt_sub=0.25)
    n_surv = torch.clamp(ode.n_surv, min=1e-300)
    log10_n = torch.log10(n_surv)
    tcp = ode.tcp_eot
    d_tot = (d_t * m_t.to(dt)).sum(dim=1)
    tau = torch.where(m_t & (d_t > 0), d_t / dr_t, torch.zeros_like(d_t))
    t_end = (t_t + tau).masked_fill(~m_t, 0.0).max(dim=1).values
    t0 = t_t.masked_fill(~m_t, 1e12).min(dim=1).values
    ott_days = (t_end - t0) / 24.0
    q_cache: dict[float, Tensor] = {}

    def _qeff(th: float) -> Tensor:
        if th not in q_cache:
            q_cache[th] = markov_lea_catcheside_cuda(
                d_t, t_t, dr_t, th, mask=m_t, _validated=True
            ).q_eff_total
        return q_cache[th]

    oar_ntcps: list[Tensor] = []
    cv = torch.zeros_like(d_tot)
    n47_pplus_np: np.ndarray | None = None
    n47_feas_np: np.ndarray | None = None

    if ctx.is_hnscc:
        ntcp31_list: list[Tensor] = []
        ntcp47_list: list[Tensor] = []
        for oid in _OPENKBP_OARS:
            sp = ctx.specs[(ctx.site_id, oid)]
            nt, _ = _lkb_ntcp(
                d_tot.unsqueeze(-1).unsqueeze(-1), _qeff(sp.t_half_o_h).unsqueeze(-1),
                ctx.s_oars[oid].unsqueeze(0), ctx.v_oars[oid].unsqueeze(0), sp,
            )
            nt31, nt47 = nt[:, ctx.idx31], nt[:, ctx.idx47]
            ntcp31_list.append(nt31)
            ntcp47_list.append(nt47)
            cv += torch.clamp(nt31.max(dim=1).values - sp.tau, min=0.0)
            oar_ntcps.append(nt31.mean(dim=1))

        if ctx.config_id == "1B_HNSCC_Hybrid":
            sp_d = ctx.specs[(ctx.site_id, "swallowing_spcm_sgl")]
            dysph = eval_christianen_logistic_cuda(
                d_t, ctx.s_spcm, ctx.v_spcm, ctx.s_sgl, ctx.v_sgl, m_t, eqd2_mode=False
            )
            nt31_d = dysph.unsqueeze(-1).expand(-1, ctx.idx31.shape[0])
            nt47_d = dysph.unsqueeze(-1).expand(-1, ctx.idx47.shape[0])
            ntcp31_list.append(nt31_d)
            ntcp47_list.append(nt47_d)
            cv += torch.clamp(dysph - sp_d.tau, min=0.0)
            oar_ntcps.append(dysph)

        prod31 = torch.ones_like(ntcp31_list[0])
        for nt31 in ntcp31_list:
            prod31 *= (1.0 - nt31)
        p_plus = (tcp.unsqueeze(-1) * prod31).mean(dim=1)
        max_ntcp = torch.stack(
            [nt.max(dim=1).values for nt in ntcp31_list], dim=1
        ).max(dim=1).values
        prod47 = torch.ones_like(ntcp47_list[0])
        for nt47 in ntcp47_list:
            prod47 *= (1.0 - nt47)
        n47_pplus_np = (tcp.unsqueeze(-1) * prod47).mean(dim=1).cpu().numpy()
        feas47 = torch.ones_like(ntcp47_list[0], dtype=torch.bool)
        o_keys = list(_OPENKBP_OARS) + (
            ["swallowing_spcm_sgl"] if ctx.config_id == "1B_HNSCC_Hybrid" else []
        )
        for nt47, ok in zip(ntcp47_list, o_keys, strict=True):
            feas47 &= (nt47 <= ctx.specs[(ctx.site_id, ok)].tau)
        n47_feas_np = feas47.to(dt).mean(dim=1).cpu().numpy()
    else:
        for oid, _ in _TIER_B_MAP[ctx.config_id]:
            sp = ctx.specs[(ctx.site_id, oid)]
            if sp.model_family == "LKB":
                nt, eqd2 = _lkb_ntcp(
                    d_tot.unsqueeze(-1), _qeff(sp.t_half_o_h), ctx.tb_s[oid], ctx.tb_v[oid], sp
                )
                if ctx.config_id == "3_PROSTATE" and oid == "femoral_head_worst":
                    v50 = torch.where(eqd2 >= 50.0, ctx.tb_v[oid], 0.0).sum(dim=1)
                    cv += torch.clamp(v50 - 0.05, min=0.0)
                if ctx.config_id == "4_GBM" and oid == "optic_pathway":
                    cv += torch.clamp(eqd2.max(dim=1).values - 55.0, min=0.0) / 55.0
            else:
                nt = eval_huang_logistic_cuda(d_t, ctx.tb_s[oid], ctx.tb_v[oid], mask=m_t)
            cv += torch.clamp(nt - sp.tau, min=0.0)
            oar_ntcps.append(nt)
        prod = torch.ones_like(d_tot)
        for nt in oar_ntcps:
            prod *= (1.0 - nt)
        p_plus = tcp * prod
        max_ntcp = torch.stack(oar_ntcps, dim=1).max(dim=1).values

    objs = torch.stack([log10_n, *oar_ntcps, ott_days], dim=1)
    cv_np = cv.cpu().numpy()
    return {
        "objs": objs.cpu().numpy(),
        "cv": cv_np,
        "is_feasible": cv_np <= 0.0,
        "tcp_eot": tcp.cpu().numpy(),
        "log10_n_surv": log10_n.cpu().numpy(),
        "p_plus_indep": p_plus.cpu().numpy(),
        "max_oar_ntcp": max_ntcp.cpu().numpy(),
        "ott_days": ott_days.cpu().numpy(),
        "n47_p_plus_mean": n47_pplus_np,
        "n47_feas_frac": n47_feas_np,
    }
