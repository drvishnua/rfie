"""Single-owner 6-configuration non-pooled objective evaluation & dual-N0 operating points."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from rfie.physics.ntcp_cuda import (
    OarModelSpec,
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_p_plus_indep_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
    validate_non_pooled_organ_ids,
)
from rfie.physics.repair_cuda import (
    markov_lea_catcheside_cuda,
    scale_q_eff_bins,
    validate_schedule_tensors,
)
from rfie.physics.tumor_ode_cuda import (
    BatchedSiteKinetics,
    SiteKineticsParams,
    load_site_kinetics_dict,
    simulate_tumor_ode_cuda,
)

CONFIG_SITE_MAP: dict[str, str] = {
    "1A_HNSCC_Pure": "HNSCC",
    "1B_HNSCC_Hybrid": "HNSCC",
    "2A_NSCLC_Belderbos_RT": "NSCLC",
    "2B_NSCLC_Huang_CRT": "NSCLC",
    "3_PROSTATE": "PROSTATE",
    "4_GBM": "GBM",
}


@dataclass(frozen=True)
class ConfigEvalResult:
    """Evaluated 6-config radiobiological objectives and hard feasibility diagnostics."""

    config_id: str
    site_id: str
    tcp_eot: Tensor
    ntcp_by_organ: dict[str, Tensor]
    p_plus_indep: Tensor
    ott_days: Tensor
    is_feasible: Tensor
    rejection_reasons: list[str]
    secondary_metrics: dict[str, Tensor]
    dysphagia_eqd2_ntcp: Tensor | None = None
    dysphagia_eqd2_extrapolative: bool = False
    cohort_status: str = "OK"


@dataclass(frozen=True)
class OperatingPointRecord:
    """Single Arm A or Arm B operating point for dual-N0 robustness reporting."""

    arm: str
    label: str
    n0_values: Tensor
    was_clipped: Tensor
    f_clip: float
    flag: str
    achieved_baseline_tcp: Tensor


_REQUIRED_HNSCC_OPENKBP_OARS: tuple[str, ...] = (
    "spinal_cord",
    "brainstem",
    "parotid_contralateral",
    "larynx",
)


def _lkb_from_qeff(
    d_tot: Tensor, q_eff: Tensor, s_o: Tensor, v_o: Tensor, sp: OarModelSpec,
) -> tuple[Tensor, Tensor]:
    assert sp.td50_gy and sp.m_val and sp.n_val
    s = s_o.unsqueeze(0) if s_o.ndim == 1 else s_o
    v = v_o.unsqueeze(0) if v_o.ndim == 1 else v_o
    bed = s * d_tot + scale_q_eff_bins(s, q_eff) / sp.rho_o_gy
    eqd2 = bed / (1.0 + 2.0 / sp.rho_o_gy)
    x_pos = torch.clamp(eqd2, min=0.0)
    x_max = x_pos.amax(dim=-1, keepdim=True)
    ratio = torch.where(x_max > 0.0, x_pos / torch.clamp(x_max, min=1e-30), 0.0)
    geud = x_max.squeeze(-1) * torch.pow(
        torch.sum(v * torch.pow(ratio, 1.0 / sp.n_val), dim=-1), sp.n_val
    )
    z = (geud - sp.td50_gy) / (sp.m_val * sp.td50_gy)
    ntcp = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return ntcp, eqd2


def _compute_eqd2_point(
    d_tot: Tensor, q_eff: Tensor, s_pt: Tensor, rho_o: float,
) -> Tensor:
    bed = s_pt * d_tot + scale_q_eff_bins(s_pt, q_eff) / rho_o
    return (bed / (1.0 + 2.0 / rho_o)).squeeze(-1)


def _compute_ott_days(d: Tensor, t: Tensor, dr: Tensor, m: Tensor) -> Tensor:
    act = m & (d > 0.0)
    has_act = act.any(dim=1)
    tau = torch.where(act, d / dr, 0.0)
    t_first = torch.where(act, t, float("inf")).amin(dim=1)
    t_last = torch.where(act, t + tau, float("-inf")).amax(dim=1)
    return torch.where(has_act, (t_last - t_first) / 24.0, 0.0)


def _config_organ_specs(
    config_id: str,
    specs: dict[tuple[str, str], OarModelSpec],
    dvhs: dict[str, dict[str, Any]],
) -> list[tuple[str, OarModelSpec, Tensor, Tensor]]:
    if config_id not in CONFIG_SITE_MAP:
        raise ValueError(f"Unknown config_id {config_id!r}")
    site = CONFIG_SITE_MAP[config_id]
    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        su = torch.linspace(0.08, 0.75, 20, dtype=torch.float64)
        vu = torch.full((20,), 0.05, dtype=torch.float64)
        rows: list[tuple[str, OarModelSpec, Tensor, Tensor]] = [
            (oid, specs[("HNSCC", oid)], su * mult, vu)
            for oid, mult in (
                ("spinal_cord", 0.60), ("brainstem", 0.55),
                ("parotid_contralateral", 0.45), ("larynx", 0.65),
            )
        ]
        if config_id == "1B_HNSCC_Hybrid":
            spcm = dvhs["HNSCC_HYBRID_swallowing_spcm"]
            rows.append((
                "swallowing_spcm_sgl", specs[("HNSCC", "swallowing_spcm_sgl")],
                torch.tensor(spcm["s_Ok"], dtype=torch.float64),
                torch.tensor(spcm["v_Ok"], dtype=torch.float64),
            ))
        return rows
    if config_id in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT"):
        es_id = (
            "esophagus_acute_rt_alone_belderbos2005"
            if config_id == "2A_NSCLC_Belderbos_RT"
            else "esophagus_acute_crt_huang2012"
        )
        pairs = [
            ("normal_lungs", "NSCLC_normal_lungs"), (es_id, "NSCLC_esophagus_acute"),
            ("spinal_cord", "NSCLC_spinal_cord"), ("pericardium", "NSCLC_pericardium"),
        ]
    elif config_id == "3_PROSTATE":
        pairs = [
            ("rectum", "PROSTATE_rectum"), ("urinary_bladder", "PROSTATE_urinary_bladder"),
            ("femoral_head_worst", "PROSTATE_femoral_head_worst"),
        ]
    else:
        pairs = [
            ("brainstem", "GBM_brainstem"), ("optic_pathway", "GBM_optic_pathway"),
            ("normal_brain", "GBM_normal_brain"),
        ]
    return [
        (
            oid, specs[(site, oid)],
            torch.tensor(dvhs[dkey]["s_Ok"], dtype=torch.float64),
            torch.tensor(dvhs[dkey]["v_Ok"], dtype=torch.float64),
        )
        for oid, dkey in pairs
    ]


def evaluate_config_cuda(
    config_id: str,
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    *,
    mask: Tensor | None = None,
    stratum: str = "Moderate_Sparing",
    kinetics: SiteKineticsParams | BatchedSiteKinetics | None = None,
    custom_dvhs: dict[str, tuple[Tensor, Tensor]] | None = None,
    d003cc_s: dict[str, Tensor | float] | None = None,
    dt_sub: float = 0.25,
    n0_override: float | Tensor | None = None,
    allow_synthetic_hnscc_smoke: bool = False,
    build_reason_strings: bool = True,
) -> ConfigEvalResult:
    """Evaluate one of the 6 strictly non-pooled clinical configurations across [B, n]."""
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        b_sz, dt, dev = d.shape[0], d.dtype, d.device
        site = CONFIG_SITE_MAP[config_id]
        if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid") and not allow_synthetic_hnscc_smoke:
            missing = [
                o for o in _REQUIRED_HNSCC_OPENKBP_OARS
                if not custom_dvhs or o not in custom_dvhs
            ]
            if missing:
                raise ValueError(
                    f"{config_id} requires real OpenKBP custom_dvhs for {missing}; "
                    "pass allow_synthetic_hnscc_smoke=True only for synthetic smoke tests"
                )
        kin = kinetics if kinetics is not None else load_site_kinetics_dict()[site]
        specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
        dvhs = load_tier_b_dvhs(stratum)

        ode_res = simulate_tumor_ode_cuda(
            d, t, dr, kin, mask=m, dt_sub=dt_sub, n0_override=n0_override
        )
        ott_days = _compute_ott_days(d, t, dr, m)
        d_tot = torch.sum(torch.where(m, d, 0.0), dim=1, keepdim=True)
        q_cache: dict[float, Tensor] = {}

        org_rows = _config_organ_specs(config_id, specs, dvhs)
        validate_non_pooled_organ_ids([o[0] for o in org_rows])

        ntcp_map: dict[str, Tensor] = {}
        sec_metrics: dict[str, Tensor] = {}
        feas = torch.ones((b_sz,), dtype=torch.bool, device=dev)
        reasons: list[list[str]] = [[] for _ in range(b_sz)] if build_reason_strings else []
        dysph_eqd2: Tensor | None = None

        def _flag_fail(cond_fail: Tensor, msg: str) -> None:
            nonlocal feas
            feas = feas & (~cond_fail)
            if build_reason_strings:
                for idx in torch.nonzero(cond_fail, as_tuple=False).flatten().cpu().tolist():
                    reasons[int(idx)].append(msg)

        for oid, sp, s_def, v_def in org_rows:
            s_o, v_o = custom_dvhs[oid] if (custom_dvhs and oid in custom_dvhs) else (s_def, v_def)
            s_o, v_o = s_o.to(dtype=dt, device=dev), v_o.to(dtype=dt, device=dev)
            if sp.model_family == "LKB":
                if sp.t_half_o_h not in q_cache:
                    q_cache[sp.t_half_o_h] = markov_lea_catcheside_cuda(
                        d, t, dr, sp.t_half_o_h, m, _validated=True
                    ).q_eff_total
                q_eff = q_cache[sp.t_half_o_h]
                ntcp_o, eqd2_o = _lkb_from_qeff(d_tot, q_eff, s_o, v_o, sp)
            elif oid == "swallowing_spcm_sgl":
                if custom_dvhs and "swallowing_sgl" in custom_dvhs:
                    s2_raw, v2_raw = custom_dvhs["swallowing_sgl"]
                    s2, v2 = s2_raw.to(dtype=dt, device=dev), v2_raw.to(dtype=dt, device=dev)
                else:
                    sgl = dvhs["HNSCC_HYBRID_swallowing_sgl"]
                    s2 = torch.tensor(sgl["s_Ok"], dtype=dt, device=dev)
                    v2 = torch.tensor(sgl["v_Ok"], dtype=dt, device=dev)
                ntcp_o = eval_christianen_logistic_cuda(d, s_o, v_o, s2, v2, m)
                dysph_eqd2 = eval_christianen_logistic_cuda(
                    d, s_o, v_o, s2, v2, m, eqd2_mode=True,
                    t_start_h=t, dose_rate_gy_h=dr, t_half_o_h=sp.t_half_o_h,
                )
                q_eff = torch.empty(0)
                eqd2_o = None
            else:
                ntcp_o = eval_huang_logistic_cuda(d, s_o, v_o, m)
                q_eff = torch.empty(0)
                eqd2_o = None

            ntcp_map[oid] = ntcp_o
            _flag_fail(ntcp_o > sp.tau, f"OAR_NTCP_CAP_EXCEEDED:{oid}")

            if oid in ("spinal_cord", "brainstem", "optic_pathway") and eqd2_o is not None:
                if d003cc_s and oid in d003cc_s:
                    s_pt = torch.as_tensor(d003cc_s[oid], dtype=dt, device=dev).reshape(-1, 1)
                    dmax_eqd2 = _compute_eqd2_point(d_tot, q_eff, s_pt, sp.rho_o_gy)
                else:
                    dmax_eqd2 = eqd2_o.amax(dim=-1)
                sec_metrics[f"{oid}_dmax_eqd2_gy"] = dmax_eqd2
                # Only optic_pathway D_max_EQD2 <= 55 Gy is a manifest-locked mandatory hard cap;
                # spinal_cord (50 Gy) & brainstem (54 Gy) are logged in secondary_metrics only.
                if config_id == "4_GBM" and oid == "optic_pathway":
                    _flag_fail(dmax_eqd2 > 55.0, "GBM_OPTIC_DMAX_GT_55GY")
            elif config_id == "3_PROSTATE" and oid == "femoral_head_worst" and eqd2_o is not None:
                v_norm = v_o.unsqueeze(0) if v_o.ndim == 1 else v_o
                v50 = torch.sum(torch.where(eqd2_o >= 50.0, v_norm, 0.0), dim=-1)
                sec_metrics["femoral_head_v50_eqd2"] = v50
                _flag_fail(v50 >= 0.05, "PROSTATE_FEMORAL_V50_GE_5PCT")

        p_plus = eval_p_plus_indep_cuda(ode_res.tcp_eot, ntcp_map)
        any_feas = bool(torch.any(feas))
        cohort_status = "OK"
        if config_id == "2B_NSCLC_Huang_CRT" and not any_feas:
            cohort_status = "NO_FEASIBLE_CANDIDATE_FOUND"
            rej_strings = (
                ["NO_FEASIBLE_CANDIDATE_FOUND" for _ in range(b_sz)] if build_reason_strings else []
            )
        else:
            rej_strings = (
                [";".join(r) if r else "" for r in reasons] if build_reason_strings else []
            )

        return ConfigEvalResult(
            config_id=config_id, site_id=site, tcp_eot=ode_res.tcp_eot,
            ntcp_by_organ=ntcp_map, p_plus_indep=p_plus, ott_days=ott_days,
            is_feasible=feas, rejection_reasons=rej_strings, secondary_metrics=sec_metrics,
            dysphagia_eqd2_ntcp=dysph_eqd2,
            dysphagia_eqd2_extrapolative=(config_id == "1B_HNSCC_Hybrid"),
            cohort_status=cohort_status,
        )


def solve_dual_n0_operating_points(
    site_id: str,
    d_std_gy: Tensor,
    t_std_h: Tensor,
    dr_std_gy_h: Tensor,
    *,
    kinetics: SiteKineticsParams | BatchedSiteKinetics | None = None,
    mask: Tensor | None = None,
    dt_sub: float = 0.25,
) -> list[OperatingPointRecord]:
    """Compute Arm A (p_base in {0.50, 0.70, 0.85} clipped [1e5, 1e10]) and Arm B fixed N0s."""
    kin = kinetics if kinetics is not None else load_site_kinetics_dict()[site_id]
    n0_ref = 1.0e7
    base_res = simulate_tumor_ode_cuda(
        d_std_gy, t_std_h, dr_std_gy_h, kin, mask=mask, dt_sub=dt_sub, n0_override=n0_ref
    )
    u_surv = torch.clamp(base_res.n_surv / n0_ref, min=1.0e-30)

    records: list[OperatingPointRecord] = []
    for p_base in (0.50, 0.70, 0.85):
        n0_raw = -torch.log(torch.full_like(u_surv, p_base)) / u_surv
        was_clipped = (n0_raw < 1.0e5) | (n0_raw > 1.0e10)
        n0_clip = torch.clamp(n0_raw, min=1.0e5, max=1.0e10)
        f_clip = float(was_clipped.to(torch.float64).mean().item())
        flag = "PRIOR_RANGE_CLIPPING_GT_5PCT" if f_clip > 0.05 else "OK"
        ach = simulate_tumor_ode_cuda(
            d_std_gy, t_std_h, dr_std_gy_h, kin, mask=mask, dt_sub=dt_sub, n0_override=n0_clip
        )
        records.append(OperatingPointRecord(
            arm="Arm_A", label=f"p_base={p_base:.2f}", n0_values=n0_clip,
            was_clipped=was_clipped, f_clip=f_clip, flag=flag, achieved_baseline_tcp=ach.tcp_eot,
        ))

    for n0_fixed in (1.0e6, 1.0e7, 1.0e8):
        res_b = simulate_tumor_ode_cuda(
            d_std_gy, t_std_h, dr_std_gy_h, kin, mask=mask, dt_sub=dt_sub, n0_override=n0_fixed
        )
        n0_t = torch.full_like(u_surv, n0_fixed)
        zeros_b = torch.zeros_like(u_surv, dtype=torch.bool)
        records.append(OperatingPointRecord(
            arm="Arm_B", label=f"N0={n0_fixed:.0e}", n0_values=n0_t,
            was_clipped=zeros_b, f_clip=0.0, flag="OK", achieved_baseline_tcp=res_b.tcp_eot,
        ))
    return records
