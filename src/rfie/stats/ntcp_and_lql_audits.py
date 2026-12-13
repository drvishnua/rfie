"""Two-level NTCP sweeps, LQL high-dose OAR audit, & W_95/5 window audit (Phase 5)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from rfie.config import MANIFEST_DIR, REPO_ROOT
from rfie.physics.ntcp_cuda import (
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
)
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.repair_cuda import g_safe_torch, markov_lea_catcheside_cuda
from rfie.physics.windows_cuda import solve_w95_5_window_cuda
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.search.tier2_init import (
    ScheduleGenome,
    genome_from_lists,
    pack_genomes_padded,
    standard_clinical_genome,
)
from rfie.stats.copula import load_ntcp_registry_specs as load_copula_specs
from rfie.stats.copula import (
    map_outer_epistemic_to_organs,
    sample_inner_patient_susceptibility,
    sample_latent_copula,
)

ALL_6_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)


def _eval_lql_vs_lq_oar(
    config_id: str,
    g: ScheduleGenome,
    *,
    delta_lql: float = 0.10,
    cohort: OpenKbpHnsccCohort | None = None,
    dev: torch.device,
) -> dict[str, Any]:
    """Compare exact LQ vs Guerrero-Li LQL (uses_geff_approximation=True) OAR NTCPs."""
    site_id = CONFIG_SITE_MAP[config_id]
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    dp, tp, drp, mp = pack_genomes_padded([g])
    d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
    t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
    dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
    m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
    lql_scale = g_safe_torch(delta_lql * d_t)

    tb = None if config_id == "1A_HNSCC_Pure" else load_tier_b_dvhs("Moderate_Sparing")
    max_abs_delta = 0.0
    lq_feas, lql_feas = True, True
    by_oar: dict[str, Any] = {}

    oids = list(_OPENKBP_OARS) + (["swallowing_spcm_sgl"] if config_id == "1B_HNSCC_Hybrid" else [])
    pairs = [(o, o) for o in oids] if "HNSCC" in config_id else list(_TIER_B_MAP[config_id])
    for oid, tb_k in pairs:
        sp = specs[(site_id, oid)]
        if sp.model_family == "LKB":
            assert sp.td50_gy and sp.m_val and sp.n_val
            rep = markov_lea_catcheside_cuda(d_t, t_t, dr_t, sp.t_half_o_h, mask=m_t, _validated=True)  # noqa: E501
            q_lq = rep.q_eff_total
            q_lql = torch.sum(rep.q_eff_per_fx * lql_scale, dim=1)
            if "HNSCC" in config_id:
                assert cohort is not None
                s_o = cohort.s_by_oar[oid].to(dev).unsqueeze(0)
                v_o = cohort.v_by_oar[oid].to(dev).unsqueeze(0)
                n_lq, _, _ = eval_lkb_from_qeff_cuda(d_tot.view(1, 1, 1), q_lq.view(1, 1), s_o, v_o, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy)  # noqa: E501
                n_lql, _, _ = eval_lkb_from_qeff_cuda(d_tot.view(1, 1, 1), q_lql.view(1, 1), s_o, v_o, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy)  # noqa: E501
                val_lq, val_lql = float(n_lq.mean().item()), float(n_lql.mean().item())
            else:
                assert tb is not None
                s_o = torch.tensor(tb[tb_k]["s_Ok"], dtype=torch.float64, device=dev)
                v_o = torch.tensor(tb[tb_k]["v_Ok"], dtype=torch.float64, device=dev)
                n_lq, _, _ = eval_lkb_from_qeff_cuda(d_tot.view(1, 1), q_lq, s_o, v_o, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy)  # noqa: E501
                n_lql, _, _ = eval_lkb_from_qeff_cuda(d_tot.view(1, 1), q_lql, s_o, v_o, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy)  # noqa: E501
                val_lq, val_lql = float(n_lq.item()), float(n_lql.item())
            d_nt = val_lql - val_lq
            max_abs_delta = max(max_abs_delta, abs(d_nt))
            lq_feas &= (val_lq <= sp.tau)
            lql_feas &= (val_lql <= sp.tau)
            by_oar[oid] = {
                "lql_applicability": "APPLICABLE_LKB_EQD2",
                "ntcp_lq": round(val_lq, 6), "ntcp_lql": round(val_lql, 6),
                "delta_lql_minus_lq": round(d_nt, 6), "tau": sp.tau,
            }
        else:
            assert tb is not None
            if oid == "swallowing_spcm_sgl":
                val_lq = float(eval_christianen_logistic_cuda(
                    d_t,
                    torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                    torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                    torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                    torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                    m_t, eqd2_mode=False,
                ).item())
            else:
                s_o = torch.tensor(tb[tb_k]["s_Ok"], dtype=torch.float64, device=dev)
                v_o = torch.tensor(tb[tb_k]["v_Ok"], dtype=torch.float64, device=dev)
                val_lq = float(eval_huang_logistic_cuda(d_t, s_o, v_o, mask=m_t).item())
            lq_feas &= (val_lq <= sp.tau)
            lql_feas &= (val_lq <= sp.tau)
            by_oar[oid] = {
                "lql_applicability": "NOT_APPLICABLE_PHYSICAL_MEAN_DOSE_LOGISTIC",
                "ntcp_lq": round(val_lq, 6), "ntcp_lql": None,
                "delta_lql_minus_lq": None, "tau": sp.tau,
                "note": "Logistic physical/raw-dose model is invariant to LQL EQD2",
            }
    return {
        "scope_qualification": "LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL",
        "uses_geff_approximation": True,
        "max_dose_gy": round(float(np.max(g.doses)), 4),
        "lq_feasible": lq_feas,
        "lql_feasible": lql_feas,
        "feasibility_flipped": (lq_feas != lql_feas),
        "max_abs_delta_ntcp_lkb_only": round(max_abs_delta, 6),
        "max_abs_delta_ntcp": round(max_abs_delta, 6),
        "by_oar": by_oar,
    }


def _load_tier2_champions() -> dict[str, dict[str, ScheduleGenome]]:
    """Load top primary_le_8Gy and exploratory_gt_8Gy champions from Tier 2 Pareto fronts."""
    tbl = pq.read_table(
        REPO_ROOT / "results" / "phase3" / "tier2_nsga3_pareto_fronts.parquet",
        columns=["site_config", "domain", "p_plus_indep", "payload_json"],
    )
    best: dict[str, dict[str, tuple[float, ScheduleGenome]]] = {c: {} for c in ALL_6_CONFIGS}
    cfgs = tbl.column("site_config").to_pylist()
    doms = tbl.column("domain").to_pylist()
    pps = tbl.column("p_plus_indep").to_pylist()
    pls = tbl.column("payload_json").to_pylist()
    for cid, dom, pp, pl_s in zip(cfgs, doms, pps, pls, strict=True):
        if cid not in best:
            continue
        cur = best[cid].get(dom)
        if cur is None or float(pp) > cur[0]:
            pl = json.loads(str(pl_s))
            best[cid][dom] = (float(pp), genome_from_lists(pl["d"], pl["t"], pl["dr"]))
    return {c: {d: v[1] for d, v in dmap.items()} for c, dmap in best.items()}


@torch.inference_mode()
def run_ntcp_lql_w95_5_audits(
    h1b_genomes: dict[str, ScheduleGenome],
    h1a_genomes: dict[str, ScheduleGenome],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    n_outer: int = 256,
    seed: int = 2026650,
    smoke: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Level 1/2 NTCP sweeps, LQL high-dose audit, and W_95/5 window audit."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    cop_specs = load_copula_specs(MANIFEST_DIR / "clinical_ntcp_registry.csv")
    specs_map = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}

    # 1. Level 1 correlation scenario sweep across all 6 configs.
    scenarios = {"zero": (0.0, 0.0, 0.0), "baseline": (0.5, 0.25, 0.25), "high_corr": (0.85, 0.70, 0.70)}  # noqa: E501
    level1_sweep: dict[str, Any] = {
        "ntcp_framework_label": "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR",
        "scenarios": {},
    }
    for s_name, (rw, rc, rr) in scenarios.items():
        z_out, _ = sample_latent_copula(n_outer, len(cop_specs), rw, rc, rr, np.random.default_rng(seed))  # noqa: E501
        outer_map = map_outer_epistemic_to_organs(z_out, cop_specs)
        sc_res: dict[str, Any] = {}
        for cid in ALL_6_CONFIGS:
            site_id = CONFIG_SITE_MAP[cid]
            g = h1a_genomes[cid]
            dp, tp, drp, mp = pack_genomes_padded([g])
            d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
            t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
            dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
            m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
            d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
            tb = None if cid == "1A_HNSCC_Pure" else load_tier_b_dvhs("Moderate_Sparing")
            comp_surv = np.ones(n_outer, dtype=np.float64)
            oids = list(_OPENKBP_OARS) if "HNSCC" in cid else [o for o, _ in _TIER_B_MAP[cid]]
            for idx_o, oid in enumerate(oids):
                sp = specs_map[(site_id, oid)]
                if sp.model_family != "LKB":
                    continue
                assert sp.td50_gy and sp.m_val and sp.n_val
                om = outer_map[f"{site_id}__{oid}"]
                q_v = markov_lea_catcheside_cuda(
                    d_t.expand(n_outer, -1), t_t.expand(n_outer, -1), dr_t.expand(n_outer, -1),
                    torch.tensor(om["T_half_O_pop"], dtype=torch.float64, device=dev),
                    mask=m_t.expand(n_outer, -1), _validated=True,
                ).q_eff_total
                td50_t = torch.tensor(om["TD50_pop"], dtype=torch.float64, device=dev)
                m_v = torch.tensor(om["m_pop"], dtype=torch.float64, device=dev)
                n_v = torch.tensor(om["n_pop"], dtype=torch.float64, device=dev)
                if "HNSCC" in cid:
                    assert cohort is not None
                    nt, _, _ = eval_lkb_from_qeff_cuda(
                        d_tot.view(1, 1, 1).expand(n_outer, 1, 1), q_v.view(n_outer, 1),
                        cohort.s_by_oar[oid].to(dev).unsqueeze(0),
                        cohort.v_by_oar[oid].to(dev).unsqueeze(0),
                        td50_t, m_v, n_v, sp.rho_o_gy,
                    )
                    nt_np = nt.mean(dim=1).cpu().numpy()
                else:
                    assert tb is not None
                    tb_k = _TIER_B_MAP[cid][idx_o][1]
                    nt, _, _ = eval_lkb_from_qeff_cuda(
                        d_tot.view(1, 1).expand(n_outer, 1), q_v,
                        torch.tensor(tb[tb_k]["s_Ok"], dtype=torch.float64, device=dev),
                        torch.tensor(tb[tb_k]["v_Ok"], dtype=torch.float64, device=dev),
                        td50_t, m_v, n_v, sp.rho_o_gy,
                    )
                    nt_np = nt.cpu().numpy()
                comp_surv *= (1.0 - nt_np)
            comp_ntcp = 1.0 - comp_surv
            sc_res[cid] = {
                "mean_comp_ntcp": round(float(np.mean(comp_ntcp)), 6),
                "q95_comp_ntcp": round(float(np.quantile(comp_ntcp, 0.95)), 6),
            }
        level1_sweep["scenarios"][s_name] = sc_res

    # 2. Level 2 inner heterogeneity grid sweep (3x3x3 = 27 combinations).
    level2_grid: list[dict[str, Any]] = []
    tb_m = load_tier_b_dvhs("Moderate_Sparing")
    prostate_specs = [sp for sp in cop_specs if sp["site_id"] == "PROSTATE"]
    g_p = h1a_genomes["3_PROSTATE"]
    dp, tp, drp, mp = pack_genomes_padded([g_p])
    d_p = torch.tensor(dp, dtype=torch.float64, device=dev).expand(n_outer, -1)
    t_p = torch.tensor(tp, dtype=torch.float64, device=dev).expand(n_outer, -1)
    dr_p = torch.tensor(drp, dtype=torch.float64, device=dev).expand(n_outer, -1)
    m_p = torch.tensor(mp, dtype=torch.bool, device=dev).expand(n_outer, -1)
    d_tot_p = (d_p * m_p.to(torch.float64)).sum(dim=1, keepdim=True)
    for sp_pat in (0.0, 0.08, 0.15):
        for s_log in (0.0, 0.40, 0.80):
            for rho_p in (0.0, 0.25, 0.50):
                in_re, _, _ = sample_inner_patient_susceptibility(
                    n_outer, prostate_specs, rho_p, sp_pat, s_log, np.random.default_rng(seed + 11)
                )
                surv = np.ones(n_outer, dtype=np.float64)
                for sp_c in prostate_specs:
                    tb_k = f"PROSTATE_{sp_c['organ_id']}"
                    q_v = markov_lea_catcheside_cuda(d_p, t_p, dr_p, sp_c["t_half_med_h"], mask=m_p, _validated=True).q_eff_total  # noqa: E501
                    nt, _, _ = eval_lkb_from_qeff_cuda(
                        d_tot_p, q_v,
                        torch.tensor(tb_m[tb_k]["s_Ok"], dtype=torch.float64, device=dev),
                        torch.tensor(tb_m[tb_k]["v_Ok"], dtype=torch.float64, device=dev),
                        torch.tensor(sp_c["TD50"] * in_re[sp_c["name"]]["td50_mult"], dtype=torch.float64, device=dev),  # noqa: E501
                        sp_c["m"], sp_c["n"], sp_c["rho_O"],
                    )
                    surv *= (1.0 - nt.cpu().numpy())
                level2_grid.append({
                    "sigma_pat": sp_pat, "sigma_logit": s_log, "rho_pat": rho_p,
                    "prostate_mean_comp_ntcp": round(float(np.mean(1.0 - surv)), 6),
                })

    # 3. LQL high-dose OAR audit (primary_le_8Gy vs exploratory_gt_8Gy).
    t2_champs = _load_tier2_champions()
    lql_audit: dict[str, Any] = {
        "scope_qualification": "LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL"
    }
    for cid in ALL_6_CONFIGS:
        lql_audit[cid] = {
            dom: _eval_lql_vs_lq_oar(cid, g, cohort=cohort if "HNSCC" in cid else None, dev=dev)
            for dom, g in t2_champs[cid].items()
        }

    # 4. W_95/5 therapeutic window audit across S_std, h1b_champion, best_h1a.
    w95_audit: dict[str, Any] = {}
    custom_1a = (
        {o: (cohort.s_by_oar[o].mean(dim=0), cohort.v_by_oar[o].mean(dim=0)) for o in _OPENKBP_OARS}
        if cohort is not None else None
    )
    w95_cfgs = ("1A_HNSCC_Pure", "2B_NSCLC_Huang_CRT") if smoke else ALL_6_CONFIGS
    w95_roles = ("S_std", "best_h1a") if smoke else ("S_std", "h1b_champion", "best_h1a")
    for cid in w95_cfgs:
        w95_audit[cid] = {}
        role_map = {"S_std": standard_clinical_genome(cid), "h1b_champion": h1b_genomes[cid], "best_h1a": h1a_genomes[cid]}  # noqa: E501
        for role in w95_roles:
            g = role_map[role]
            gaps = np.diff(g.to_start_times()) - (g.doses[:-1] / g.dose_rates[:-1])
            gaps_t = torch.tensor(np.maximum(gaps, 0.0), dtype=torch.float64, device=dev)
            res_w = solve_w95_5_window_cuda(
                cid,
                torch.tensor(g.doses, dtype=torch.float64, device=dev),
                gaps_t,
                torch.tensor(g.dose_rates, dtype=torch.float64, device=dev),
                custom_dvhs=custom_1a if "HNSCC" in cid else None,
                allow_synthetic_hnscc_smoke=(custom_1a is None and "HNSCC" in cid),
            )
            w95_audit[cid][role] = {
                "attainable": res_w.attainable, "status": res_w.status,
                "zero_dose_ntcp": round(res_w.zero_dose_ntcp, 6),
                "w95_5_ratio": round(res_w.w95_5_ratio, 6) if res_w.w95_5_ratio is not None else None,  # noqa: E501
                "limiting_oar": res_w.limiting_oar_at_ntcp05,
            }

    return {
        "ntcp_framework_labels": [
            "PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR",
            "PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION",
        ],
        "level1_copula_sweep": level1_sweep,
        "level2_heterogeneity_grid": level2_grid,
        "lql_high_dose_oar_audit": lql_audit,
        "w95_5_therapeutic_window": w95_audit,
    }
