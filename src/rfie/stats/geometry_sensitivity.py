"""Independent-per-organ Tier B & OpenKBP N=167 3-OAR geometry sensitivity (Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from rfie.config import REPO_ROOT
from rfie.physics.ntcp_cuda import (
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
)
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.search.tier2_init import ScheduleGenome, pack_genomes_padded, standard_clinical_genome

_STRATA_3: tuple[str, ...] = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
_3OAR_TAG = "EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY"


@torch.inference_mode()
def run_independent_tier_b_geometry_sensitivity(
    h1b_genomes: dict[str, ScheduleGenome],
    h1a_genomes: dict[str, ScheduleGenome],
    *,
    v_geom: int = 2000,
    seed: int = 2026701,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Sample each OAR's Tier B sparing archetype independently across V_geom patients."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    rng = np.random.default_rng(seed)
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    kin_map = load_site_kinetics_dict()
    tb_all = {st: load_tier_b_dvhs(st) for st in _STRATA_3}
    out: dict[str, Any] = {}

    for cid in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"):
        site_id = CONFIG_SITE_MAP[cid]
        kin = kin_map[site_id]
        pairs = _TIER_B_MAP[cid]
        k_oars = len(pairs)
        # Independent stratum draw [V_geom, K_oars] with 1/3 each.
        st_mat = rng.integers(0, 3, size=(v_geom, k_oars), dtype=np.int64)
        corr_mat = np.atleast_2d(np.corrcoef(st_mat, rowvar=False))
        np.fill_diagonal(corr_mat, 0.0)
        max_abs_corr = float(np.max(np.abs(corr_mat))) if k_oars > 1 else 0.0

        genomes = [standard_clinical_genome(cid), h1b_genomes[cid], h1a_genomes[cid]]
        dp, tp, drp, mp = pack_genomes_padded(genomes)
        d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
        t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
        dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
        m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
        d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
        tcps = simulate_tumor_ode_fused_cuda(d_t, t_t, dr_t, kin, mask=m_t, dt_sub=0.25).tcp_eot.cpu().numpy()  # noqa: E501

        role_res: dict[str, Any] = {}
        for r_i, role in enumerate(("S_std", "h1b_champion", "best_h1a")):
            comp_surv = np.ones(v_geom, dtype=np.float64)
            feas_all = np.ones(v_geom, dtype=bool)
            for o_i, (oid, tb_k) in enumerate(pairs):
                sp = specs[(site_id, oid)]
                s_st = torch.stack([
                    torch.tensor(tb_all[_STRATA_3[s]][tb_k]["s_Ok"], dtype=torch.float64, device=dev)  # noqa: E501
                    for s in range(3)
                ], dim=0)
                v_st = torch.stack([
                    torch.tensor(tb_all[_STRATA_3[s]][tb_k]["v_Ok"], dtype=torch.float64, device=dev)  # noqa: E501
                    for s in range(3)
                ], dim=0)
                if sp.model_family == "LKB":
                    assert sp.td50_gy and sp.m_val and sp.n_val
                    q_v = markov_lea_catcheside_cuda(
                        d_t[r_i : r_i + 1], t_t[r_i : r_i + 1], dr_t[r_i : r_i + 1],
                        sp.t_half_o_h, mask=m_t[r_i : r_i + 1], _validated=True,
                    ).q_eff_total
                    nt3, _, _ = eval_lkb_from_qeff_cuda(
                        d_tot[r_i : r_i + 1].unsqueeze(0).expand(3, -1),
                        q_v.expand(3), s_st, v_st, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
                    )
                    nt_np = nt3.cpu().numpy()[st_mat[:, o_i]]
                else:
                    nt3 = eval_huang_logistic_cuda(
                        d_t[r_i : r_i + 1].expand(3, -1), s_st, v_st, mask=m_t[r_i : r_i + 1].expand(3, -1)  # noqa: E501
                    )
                    nt_np = nt3.cpu().numpy()[st_mat[:, o_i]]
                comp_surv *= (1.0 - nt_np)
                feas_all &= (nt_np <= sp.tau)

            comp_ntcp = 1.0 - comp_surv
            p_plus = float(tcps[r_i]) * comp_surv
            role_res[role] = {
                "tcp_eot": round(float(tcps[r_i]), 6),
                "mean_p_plus_indep": round(float(np.mean(p_plus)), 6),
                "mean_comp_ntcp": round(float(np.mean(comp_ntcp)), 6),
                "feasible_frac": round(float(np.mean(feas_all)), 6),
            }
        out[cid] = {
            "v_geom": v_geom,
            "max_abs_inter_oar_stratum_corr": round(max_abs_corr, 6),
            "roles": role_res,
        }
    return out


@torch.inference_mode()
def run_openkbp_n167_3oar_sensitivity(
    h1b_1a: ScheduleGenome,
    h1a_1a: ScheduleGenome,
    *,
    parquet_path: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate 1A S_std, h1b_champion, & best_h1a on N=167 3-OAR OpenKBP sensitivity cohort."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    pq_p = parquet_path or (
        REPO_ROOT / "data" / "processed" / "openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet"  # noqa: E501
    )
    tbl = pq.read_table(pq_p)
    oars_3 = ("spinal_cord", "brainstem", "parotid_contralateral")
    oars_col = tbl.column("oars_json").to_pylist()
    n_cases = int(tbl.num_rows)
    s_arrs: dict[str, np.ndarray] = {o: np.zeros((n_cases, 20), dtype=np.float64) for o in oars_3}
    v_arrs: dict[str, np.ndarray] = {o: np.zeros((n_cases, 20), dtype=np.float64) for o in oars_3}
    for ci, oj_s in enumerate(oars_col):
        oj = json.loads(str(oj_s))
        for oid in oars_3:
            s_arrs[oid][ci] = np.asarray(oj[oid]["s_Ok"], dtype=np.float64)
            v_arrs[oid][ci] = np.asarray(oj[oid]["v_Ok"], dtype=np.float64)
    s_by_o = {o: torch.tensor(s_arrs[o], dtype=torch.float64, device=dev) for o in oars_3}
    v_by_o = {o: torch.tensor(v_arrs[o], dtype=torch.float64, device=dev) for o in oars_3}

    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    kin = load_site_kinetics_dict()["HNSCC"]
    genomes = [standard_clinical_genome("1A_HNSCC_Pure"), h1b_1a, h1a_1a]
    dp, tp, drp, mp = pack_genomes_padded(genomes)
    d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
    t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
    dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
    m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
    tcps = simulate_tumor_ode_fused_cuda(d_t, t_t, dr_t, kin, mask=m_t, dt_sub=0.25).tcp_eot.cpu().numpy()  # noqa: E501

    roles_out: dict[str, Any] = {}
    for r_i, role in enumerate(("S_std", "h1b_champion", "best_h1a")):
        surv = np.ones(n_cases, dtype=np.float64)
        feas = np.ones(n_cases, dtype=bool)
        oar_means: dict[str, float] = {}
        for oid in oars_3:
            sp = specs[("HNSCC", oid)]
            assert sp.td50_gy and sp.m_val and sp.n_val
            q_v = markov_lea_catcheside_cuda(
                d_t[r_i : r_i + 1], t_t[r_i : r_i + 1], dr_t[r_i : r_i + 1],
                sp.t_half_o_h, mask=m_t[r_i : r_i + 1], _validated=True,
            ).q_eff_total
            nt, _, _ = eval_lkb_from_qeff_cuda(
                d_tot[r_i : r_i + 1].view(1, 1, 1), q_v.view(1, 1),
                s_by_o[oid].unsqueeze(0), v_by_o[oid].unsqueeze(0),
                sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
            )
            nt_np = nt.squeeze(0).cpu().numpy()
            surv *= (1.0 - nt_np)
            feas &= (nt_np <= sp.tau)
            oar_means[oid] = round(float(np.mean(nt_np)), 6)
        roles_out[role] = {
            "tcp_eot": round(float(tcps[r_i]), 6),
            "mean_p_plus_indep": round(float(tcps[r_i] * np.mean(surv)), 6),
            "feasible_count": int(np.sum(feas)),
            "feasible_frac": round(float(np.mean(feas)), 6),
            "mean_oar_ntcp": oar_means,
        }
    return {
        "classification": _3OAR_TAG,
        "n_cases": n_cases,
        "oars_evaluated": list(oars_3),
        "roles": roles_out,
    }
