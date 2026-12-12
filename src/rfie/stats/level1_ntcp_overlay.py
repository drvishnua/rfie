"""Level 1 outer epistemic NTCP sensitivity overlay (16-row copula, non-fitted)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor

from rfie.calibration.posterior_eval_cuda import (
    CandidateSchedule,
    _get_hnscc_n31_n47_indices,
)
from rfie.config import MANIFEST_DIR
from rfie.physics.ntcp_cuda import (
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
)
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.search.tier2_init import pack_genomes_padded
from rfie.stats.copula import load_ntcp_registry_specs as load_copula_specs
from rfie.stats.copula import (
    map_outer_epistemic_to_organs,
    sample_latent_copula,
)

NTCP_FRAMEWORK_LABEL = "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR"


@torch.inference_mode()
def _eval_lkb_outer_draws(
    d_t: Tensor,
    t_t: Tensor,
    dr_t: Tensor,
    m_t: Tensor,
    d_tot: Tensor,
    s_o: Tensor,
    v_o: Tensor,
    outer_p: dict[str, np.ndarray],
    rho_o: float,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate [n_outer] NTCP for (S_std, cand) under outer (TD50, m, n, T_half_O)."""
    n_out = int(outer_p["TD50_pop"].shape[0])
    th_t = torch.tensor(outer_p["T_half_O_pop"], dtype=torch.float64, device=dev)
    d_b = torch.cat([d_t[0:1].expand(n_out, -1), d_t[1:2].expand(n_out, -1)], dim=0)
    t_b = torch.cat([t_t[0:1].expand(n_out, -1), t_t[1:2].expand(n_out, -1)], dim=0)
    dr_b = torch.cat([dr_t[0:1].expand(n_out, -1), dr_t[1:2].expand(n_out, -1)], dim=0)
    m_b = torch.cat([m_t[0:1].expand(n_out, -1), m_t[1:2].expand(n_out, -1)], dim=0)
    q_all = markov_lea_catcheside_cuda(
        d_b, t_b, dr_b, torch.cat([th_t, th_t], dim=0), mask=m_b, _validated=True
    ).q_eff_total
    q0, q1 = q_all[:n_out], q_all[n_out:]

    td50 = torch.tensor(outer_p["TD50_pop"], dtype=torch.float64, device=dev)
    m_v = torch.tensor(outer_p["m_pop"], dtype=torch.float64, device=dev)
    n_v = torch.tensor(outer_p["n_pop"], dtype=torch.float64, device=dev)

    if s_o.ndim == 2:
        nt0, _, _ = eval_lkb_from_qeff_cuda(
            d_tot[0].view(1, 1, 1).expand(n_out, 1, 1), q0.view(n_out, 1),
            s_o.unsqueeze(0), v_o.unsqueeze(0), td50, m_v, n_v, rho_o,
        )
        nt1, _, _ = eval_lkb_from_qeff_cuda(
            d_tot[1].view(1, 1, 1).expand(n_out, 1, 1), q1.view(n_out, 1),
            s_o.unsqueeze(0), v_o.unsqueeze(0), td50, m_v, n_v, rho_o,
        )
        return nt0.mean(dim=1).cpu().numpy(), nt1.mean(dim=1).cpu().numpy()

    nt0, _, _ = eval_lkb_from_qeff_cuda(
        d_tot[0].view(1, 1).expand(n_out, 1), q0, s_o, v_o, td50, m_v, n_v, rho_o
    )
    nt1, _, _ = eval_lkb_from_qeff_cuda(
        d_tot[1].view(1, 1).expand(n_out, 1), q1, s_o, v_o, td50, m_v, n_v, rho_o
    )
    return nt0.cpu().numpy(), nt1.cpu().numpy()


@torch.inference_mode()
def evaluate_level1_ntcp_overlay(
    config_id: str,
    std_cand: CandidateSchedule,
    cand: CandidateSchedule,
    e_tcp_std: float,
    e_tcp_cand: float,
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    stratum: str = "Moderate_Sparing",
    n_outer: int = 1000,
    seed: int = 5101,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate Level 1 16-row outer NTCP sensitivity for a locked candidate vs S_std."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    cop_specs = load_copula_specs(MANIFEST_DIR / "clinical_ntcp_registry.csv")
    z_out, _ = sample_latent_copula(
        n_outer, len(cop_specs), 0.5, 0.25, 0.25, np.random.default_rng(seed)
    )
    outer_map = map_outer_epistemic_to_organs(z_out, cop_specs)
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    site_id = CONFIG_SITE_MAP[config_id]

    dp, tp, drp, mp = pack_genomes_padded([std_cand.genome, cand.genome])
    d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
    t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
    dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
    m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
    tau_t = torch.where(m_t & (d_t > 0), d_t / dr_t, torch.zeros_like(d_t))
    ott = ((t_t + tau_t).masked_fill(~m_t, 0.0).max(dim=1).values
           - t_t.masked_fill(~m_t, 1e12).min(dim=1).values) / 24.0
    ott_ok = float(ott[1].item()) <= float(ott[0].item()) + 1e-6

    nt_std_by_oar: dict[str, np.ndarray] = {}
    nt_cnd_by_oar: dict[str, np.ndarray] = {}
    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        assert cohort is not None
        idx31, _ = _get_hnscc_n31_n47_indices(cohort, specs, dev)
        for oid in _OPENKBP_OARS:
            sp = specs[(site_id, oid)]
            nt0, nt1 = _eval_lkb_outer_draws(
                d_t, t_t, dr_t, m_t, d_tot,
                cohort.s_by_oar[oid].to(dev)[idx31], cohort.v_by_oar[oid].to(dev)[idx31],
                outer_map[f"{site_id}__{oid}"], sp.rho_o_gy, dev,
            )
            nt_std_by_oar[oid], nt_cnd_by_oar[oid] = nt0, nt1
        if config_id == "1B_HNSCC_Hybrid":
            tb = load_tier_b_dvhs(stratum)
            dys = eval_christianen_logistic_cuda(
                d_t,
                torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                m_t, eqd2_mode=False,
            ).cpu().numpy()
            nt_std_by_oar["swallowing_spcm_sgl"] = np.full(n_outer, float(dys[0]))
            nt_cnd_by_oar["swallowing_spcm_sgl"] = np.full(n_outer, float(dys[1]))
    else:
        tb = load_tier_b_dvhs(stratum)
        for oid, tb_k in _TIER_B_MAP[config_id]:
            sp = specs[(site_id, oid)]
            s_o = torch.tensor(tb[tb_k]["s_Ok"], dtype=torch.float64, device=dev)
            v_o = torch.tensor(tb[tb_k]["v_Ok"], dtype=torch.float64, device=dev)
            if sp.model_family == "LKB":
                nt0, nt1 = _eval_lkb_outer_draws(
                    d_t, t_t, dr_t, m_t, d_tot, s_o, v_o,
                    outer_map[f"{site_id}__{oid}"], sp.rho_o_gy, dev,
                )
            else:
                hu = eval_huang_logistic_cuda(d_t, s_o, v_o, mask=m_t).cpu().numpy()
                nt0 = np.full(n_outer, float(hu[0]))
                nt1 = np.full(n_outer, float(hu[1]))
            nt_std_by_oar[oid], nt_cnd_by_oar[oid] = nt0, nt1

    surv0 = np.ones(n_outer, dtype=np.float64)
    surv1 = np.ones(n_outer, dtype=np.float64)
    tau_ok = np.ones(n_outer, dtype=bool)
    nw_ok = np.ones(n_outer, dtype=bool)
    for oid, nt1 in nt_cnd_by_oar.items():
        nt0 = nt_std_by_oar[oid]
        tau_o = specs[(site_id, oid)].tau
        surv0 *= (1.0 - nt0)
        surv1 *= (1.0 - nt1)
        tau_ok &= (nt1 <= tau_o)
        nw_ok &= (nt1 <= np.minimum(tau_o, nt0 + 1e-6))

    d_pplus = e_tcp_cand * surv1 - e_tcp_std * surv0
    p_h1b = float(np.mean((d_pplus > 0.005) & nw_ok & ott_ok))
    return {
        "ntcp_framework_label": NTCP_FRAMEWORK_LABEL,
        "config_id": config_id,
        "stratum": stratum,
        "schedule_id": cand.schedule_id,
        "n_outer_draws": n_outer,
        "e_delta_p_plus": round(float(np.mean(d_pplus)), 6),
        "p_all_ntcp_le_tau": round(float(np.mean(tau_ok)), 6),
        "p_all_ntcp_le_s_std": round(float(np.mean(nw_ok)), 6),
        "p_h1b_level1": round(p_h1b, 6),
    }
