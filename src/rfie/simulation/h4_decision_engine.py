"""RFIE Phase 4B H4 Decision Engine: Blinded Pilot, Site IUT + Holm, & R=50 Sensitivity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import stats

from rfie.config import MANIFEST_DIR
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.search.tier2_init import ScheduleGenome, pack_genomes_padded
from rfie.simulation.mpc_particle_controller import MpcSimulationResult, _eval_oars_vp
from rfie.simulation.mpc_virtual_patients import PairedVirtualCohort
from rfie.simulation.stratified_vp import (
    LN10,
    compute_site_iut_pvalue,
    stratified_maxsafe_tango_logp_and_p,
)
from rfie.stats.copula import load_ntcp_registry_specs as load_copula_specs
from rfie.stats.copula import (
    map_outer_epistemic_to_organs,
    sample_latent_copula,
)

ERROR_CONTROL_QUAL = (
    "Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); "
    "finite-sample Hoeffding-conservative for C2/C4"
)


def size_from_blinded_pilot(
    vp: PairedVirtualCohort,
    sim: MpcSimulationResult,
    *,
    v_min: int = 2000,
    v_max: int = 5000,
    delta_ni: float = 0.02,
    alpha_step1: float = 0.00625,
    power_target: float = 0.90,
) -> dict[str, Any]:
    """Size confirmatory V_site from blinded V_pilot=300 discordance (then discard pilot)."""
    comp_std = np.any(sim.tox_std, axis=1)
    comp_mpc = np.any(sim.tox_mpc, axis=1)
    p_disc = float(np.mean(comp_std != comp_mpc))
    z_a = float(stats.norm.ppf(1.0 - alpha_step1))
    z_b = float(stats.norm.ppf(power_target))
    var_est = max(p_disc, 0.02)
    v_req = math.ceil(((z_a + z_b) ** 2 * var_est) / (delta_ni ** 2))
    underpowered = v_req > v_max
    v_locked = max(v_min, min(v_max, v_req))
    return {
        "config_id": vp.config_id,
        "v_pilot": vp.v_patients,
        "pilot_discordance_rate": round(p_disc, 6),
        "v_required_unclamped": int(v_req),
        "v_confirmatory_locked": int(v_locked),
        "flag": "UNDERPOWERED_AT_VMAX_5000_EXPLORATORY" if underpowered else "OK",
        "pilot_discarded": True,
    }


def evaluate_site_h4_safety_and_efficacy(
    vp: PairedVirtualCohort,
    sim: MpcSimulationResult,
    serial_oars: list[str],
    *,
    safety_only: bool = False,
) -> dict[str, Any]:
    """Compute exact site-level C1-C4 IUT (delegating to stratified_vp) & paired Wilcoxon."""
    comp_std = np.any(sim.tox_std, axis=1)
    comp_mpc = np.any(sim.tox_mpc, axis=1)
    n_strata = len(vp.strata_n)
    n10_g: list[int] = []
    n01_g: list[int] = []
    for s in range(n_strata):
        m = vp.stratum_idx == s
        n10_g.append(int(np.sum(comp_mpc[m] & (~comp_std[m]))))
        n01_g.append(int(np.sum((~comp_mpc[m]) & comp_std[m])))

    _, lp_c1 = stratified_maxsafe_tango_logp_and_p(
        np.array([n10_g]), np.array([n01_g]), vp.strata_n, d0=0.02
    )
    k_mpc_comp = int(np.sum(comp_mpc))

    oar_names = [sp["organ_id"] for sp in vp.organ_specs]
    lp_c3_list: list[float] = []
    k_ser_list: list[int] = []
    d_ser_list: list[float] = []
    for oid in serial_oars:
        if oid not in oar_names:
            continue
        j = oar_names.index(oid)
        s_std = sim.tox_std[:, j]
        s_mpc = sim.tox_mpc[:, j]
        s10, s01 = [], []
        for s in range(n_strata):
            m = vp.stratum_idx == s
            s10.append(int(np.sum(s_mpc[m] & (~s_std[m]))))
            s01.append(int(np.sum((~s_mpc[m]) & s_std[m])))
        _, lp3 = stratified_maxsafe_tango_logp_and_p(
            np.array([s10]), np.array([s01]), vp.strata_n, d0=0.010
        )
        lp_c3_list.append(float(lp3[0]))
        k_ser_list.append(int(np.sum(s_mpc)))
        d_ser_list.append(float(np.mean(s_mpc) - np.mean(s_std)))

    iut = compute_site_iut_pvalue(
        float(lp_c1[0]), k_mpc_comp, vp.v_patients,
        log10_p_c3_list=lp_c3_list if lp_c3_list else None,
        k_mpc_ser_list=k_ser_list if k_ser_list else None,
        delta_hat_ser_list=d_ser_list if d_ser_list else None,
    )
    lp_c2 = float(stats.binom.logcdf(k_mpc_comp, vp.v_patients, 0.12) / LN10)
    veto_reasons: list[str] = []
    if k_mpc_comp / vp.v_patients > 0.10:
        veto_reasons.append(f"hat_p_MPC={k_mpc_comp / vp.v_patients:.4f}>0.10")
    c3_map, c4_map = {}, {}
    for oid_s, lp3_val, k_ser, d_ser in zip(
        [o for o in serial_oars if o in oar_names], lp_c3_list, k_ser_list, d_ser_list, strict=True
    ):
        lp4 = float(stats.binom.logcdf(k_ser, vp.v_patients, 0.015) / LN10)
        c3_map[oid_s] = {"log10_p": round(lp3_val, 6), "p": float(10.0**lp3_val) if lp3_val > -300 else 0.0}  # noqa: E501
        c4_map[oid_s] = {"log10_p": round(lp4, 6), "p": float(10.0**lp4) if lp4 > -300 else 0.0}
        if d_ser > 0.005:
            veto_reasons.append(f"{oid_s}:delta_ser={d_ser:.4f}>0.005")
        if k_ser / vp.v_patients > 0.010:
            veto_reasons.append(f"{oid_s}:rate_ser={k_ser / vp.v_patients:.4f}>0.010")

    per_oar_tox = {
        oid: {
            "std": round(float(np.mean(sim.tox_std[:, j])), 6),
            "open_loop": round(float(np.mean(sim.tox_ol[:, j])), 6),
            "mpc": round(float(np.mean(sim.tox_mpc[:, j])), 6),
        }
        for j, oid in enumerate(oar_names)
    }

    # Paired Wilcoxon on P+_indep (MPC vs S_std primary; MPC vs Open-Loop descriptive).
    diff_std = sim.p_plus_mpc - sim.p_plus_std
    diff_ol = sim.p_plus_mpc - sim.p_plus_ol
    strata_bd: dict[str, Any] = {}
    if n_strata == 3:
        for s_i, sn in enumerate(("High_Sparing", "Moderate_Sparing", "Low_Sparing")):
            m = vp.stratum_idx == s_i
            strata_bd[sn] = {
                "N": int(np.sum(m)),
                "hat_p_comp_std": round(float(np.mean(comp_std[m])), 6),
                "hat_p_comp_mpc": round(float(np.mean(comp_mpc[m])), 6),
                "hat_delta_comp": round(float(np.mean(comp_mpc[m]) - np.mean(comp_std[m])), 6),
                "median_delta_p_plus_vs_std": round(float(np.median(diff_std[m])), 6),
            }
    if np.all(np.abs(diff_std) < 1e-12):
        w_p_std = 1.0
    else:
        w_p_std = float(stats.wilcoxon(diff_std, alternative="two-sided").pvalue)
    if np.all(np.abs(diff_ol) < 1e-12):
        w_p_ol = 1.0
    else:
        w_p_ol = float(stats.wilcoxon(diff_ol, alternative="two-sided").pvalue)

    return {
        "config_id": vp.config_id,
        "v_patients": vp.v_patients,
        "strata_n": [int(x) for x in vp.strata_n],
        "safety_only": safety_only,
        "error_control_qualification": ERROR_CONTROL_QUAL,
        "hat_p_comp_std": round(float(np.mean(comp_std)), 6),
        "hat_p_comp_mpc": round(float(np.mean(comp_mpc)), 6),
        "hat_delta_comp": round(float(np.mean(comp_mpc) - np.mean(comp_std)), 6),
        "k_mpc_comp": k_mpc_comp,
        "serial_oars_checked": serial_oars,
        "serial_max_rate_mpc": round(max((k / vp.v_patients for k in k_ser_list), default=0.0), 6),
        "serial_max_delta": round(max(d_ser_list, default=0.0), 6),
        "per_oar_tox_rates": per_oar_tox,
        "iut_components": {
            "log10_p_c1": round(float(lp_c1[0]), 6),
            "p_c1": float(10.0 ** float(lp_c1[0])) if float(lp_c1[0]) > -300 else 0.0,
            "log10_p_c2": round(lp_c2, 6),
            "p_c2": float(10.0**lp_c2) if lp_c2 > -300 else 0.0,
            "c3_by_oar": c3_map,
            "c4_by_oar": c4_map,
            "i_veto": bool(veto_reasons),
            "veto_reasons": veto_reasons,
        },
        "strata_breakdown": strata_bd if strata_bd else None,
        "iut": iut,
        "median_p_plus_std": round(float(np.median(sim.p_plus_std)), 6),
        "median_p_plus_mpc": round(float(np.median(sim.p_plus_mpc)), 6),
        "median_delta_p_plus_vs_std": round(float(np.median(diff_std)), 6),
        "mean_delta_p_plus_vs_std": round(float(np.mean(diff_std)), 6),
        "wilcoxon_p_vs_std": float(w_p_std),
        "median_delta_p_plus_vs_ol": round(float(np.median(diff_ol)), 6),
        "wilcoxon_p_vs_ol": float(w_p_ol),
    }


def apply_holm_families(
    site_results: dict[str, dict[str, Any]],
    safety_sites: list[str],
    efficacy_sites: list[str],
    *,
    alpha_safety: float = 0.025,
    alpha_efficacy: float = 0.05,
) -> dict[str, Any]:
    """Apply Holm step-down to 4-site safety (log10p) and 3-site non-GBM efficacy (safety-vetoed)."""  # noqa: E501
    # 1. Safety Holm (exact unrounded log10_p_iut).
    s_sorted = sorted(safety_sites, key=lambda c: float(site_results[c]["iut"]["log10_p_iut"]))
    m_s = len(s_sorted)
    s_pass: dict[str, bool] = {}
    stopped = False
    for rank, cid in enumerate(s_sorted):
        thresh = math.log10(alpha_safety / float(m_s - rank))
        ok = (not stopped) and (float(site_results[cid]["iut"]["log10_p_iut"]) <= thresh)
        if not ok:
            stopped = True
        s_pass[cid] = ok

    # 2. Efficacy Holm (3 non-GBM sites only; safety failure strictly vetoes efficacy).
    e_sorted = sorted(efficacy_sites, key=lambda c: float(site_results[c]["wilcoxon_p_vs_std"]))
    m_e = len(e_sorted)
    e_pass: dict[str, bool] = {}
    stopped_e = False
    for rank, cid in enumerate(e_sorted):
        thresh_p = alpha_efficacy / float(m_e - rank)
        holm_ok = (not stopped_e) and (float(site_results[cid]["wilcoxon_p_vs_std"]) <= thresh_p)
        if not holm_ok:
            stopped_e = True
        med_pos = float(site_results[cid]["median_delta_p_plus_vs_std"]) > 0.0
        e_pass[cid] = bool(s_pass.get(cid, False) and holm_ok and med_pos)

    return {
        "safety_holm_alpha": alpha_safety,
        "safety_confirmed_by_site": s_pass,
        "all_4_safety_confirmed": all(s_pass.values()),
        "efficacy_holm_alpha": alpha_efficacy,
        "efficacy_confirmed_by_site": e_pass,
        "all_3_efficacy_confirmed": all(e_pass.values()),
    }


@torch.inference_mode()
def run_secondary_outer_r50(
    vp: PairedVirtualCohort,
    sim: MpcSimulationResult,
    g_std: ScheduleGenome,
    g_ol: ScheduleGenome,
    serial_oars: list[str],
    *,
    r_outer: int = 50,
    seed: int = 2026500,
    cohort: OpenKbpHnsccCohort | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate R=50 Level 1 outer copula replicates (cannot alter primary MLE verdicts)."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    cop_all = load_copula_specs(MANIFEST_DIR / "clinical_ntcp_registry.csv")
    names_cfg = {sp["name"] for sp in vp.organ_specs}
    cfg_specs = [sp for sp in cop_all if sp["name"] in names_cfg]
    z_out, _ = sample_latent_copula(r_outer, len(cfg_specs), 0.5, 0.25, 0.25, np.random.default_rng(seed))  # noqa: E501
    outer_map = map_outer_epistemic_to_organs(z_out, cfg_specs)

    dp, tp, drp, mp = pack_genomes_padded([g_std])
    v = vp.v_patients
    d_s = torch.tensor(dp, dtype=torch.float64, device=dev).expand(v, -1)
    t_s = torch.tensor(tp, dtype=torch.float64, device=dev).expand(v, -1)
    dr_s = torch.tensor(drp, dtype=torch.float64, device=dev).expand(v, -1)
    m_s = torch.tensor(mp, dtype=torch.bool, device=dev).expand(v, -1)

    d_m = torch.tensor(sim.d_delivered_mpc, dtype=torch.float64, device=dev)
    _, t_ol, dr_ol, m_ol = pack_genomes_padded([g_ol])
    n_fx = int(sim.d_delivered_mpc.shape[1])
    t_m = torch.tensor(t_ol[:, :n_fx], dtype=torch.float64, device=dev).expand(v, -1)
    dr_m = torch.tensor(dr_ol[:, :n_fx], dtype=torch.float64, device=dev).expand(v, -1)
    m_m = torch.tensor(m_ol[:, :n_fx], dtype=torch.bool, device=dev).expand(v, -1)
    case_t = torch.tensor(vp.case_idx, dtype=torch.long, device=dev)

    iut_pass_cnt = 0
    med_deltas: list[float] = []
    for r in range(r_outer):
        pop_r: dict[str, dict[str, Any]] = {}
        for sp in cfg_specs:
            nm = sp["name"]
            if sp["model_family"] == "LKB":
                pop_r[nm] = {
                    "TD50_pop": float(outer_map[nm]["TD50_pop"][r]),
                    "m_pop": float(outer_map[nm]["m_pop"][r]),
                    "n_pop": float(outer_map[nm]["n_pop"][r]),
                    "T_half_O_pop": float(outer_map[nm]["T_half_O_pop"][r]),
                }
            else:
                pop_r[nm] = {"T_half_O_pop": float(outer_map[nm]["T_half_O_pop_eqd2_sens_only"][r])}
        nt_std = _eval_oars_vp(vp, d_s, t_s, dr_s, m_s, case_t, cohort, dev, pop_override=pop_r).cpu().numpy()  # noqa: E501
        nt_mpc = _eval_oars_vp(vp, d_m, t_m, dr_m, m_m, case_t, cohort, dev, pop_override=pop_r).cpu().numpy()  # noqa: E501
        pp_std = sim.tcp_std * np.prod(1.0 - nt_std, axis=1)
        pp_mpc = sim.tcp_mpc * np.prod(1.0 - nt_mpc, axis=1)
        med_deltas.append(float(np.median(pp_mpc - pp_std)))
        sub_sim = MpcSimulationResult(
            tcp_std=sim.tcp_std, tcp_mpc=sim.tcp_mpc, tcp_ol=sim.tcp_ol,
            p_plus_std=pp_std, p_plus_mpc=pp_mpc, p_plus_ol=sim.p_plus_ol,
            tox_std=(nt_std > vp.u_tox), tox_mpc=(nt_mpc > vp.u_tox), tox_ol=sim.tox_ol,
            d_delivered_mpc=sim.d_delivered_mpc,
        )
        res_r = evaluate_site_h4_safety_and_efficacy(vp, sub_sim, serial_oars)
        if float(res_r["iut"]["log10_p_iut"]) <= math.log10(0.00625):
            iut_pass_cnt += 1

    return {
        "sensitivity_classification": "SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION",
        "config_id": vp.config_id,
        "r_outer": r_outer,
        "iut_pass_at_00625_count": iut_pass_cnt,
        "iut_pass_frac": round(iut_pass_cnt / max(r_outer, 1), 4),
        "median_delta_p_plus_across_r": round(float(np.median(med_deltas)), 6),
        "min_delta_p_plus_across_r": round(float(np.min(med_deltas)), 6),
        "max_delta_p_plus_across_r": round(float(np.max(med_deltas)), 6),
    }
