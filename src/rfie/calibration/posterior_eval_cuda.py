"""GPU-accelerated posterior schedule evaluator & locked Phase 3 candidate pool loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import Tensor

from rfie.calibration.calibration_data import load_phase4a_input_lock
from rfie.config import REPO_ROOT
from rfie.physics.ntcp_cuda import (
    OarModelSpec,
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
)
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.search.tier2_init import (
    ScheduleGenome,
    genome_from_lists,
    pack_genomes_padded,
    standard_clinical_genome,
)

_HNSCC_IDX_CACHE: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}


def _get_hnscc_n31_n47_indices(
    cohort: OpenKbpHnsccCohort, specs: dict[tuple[str, str], OarModelSpec], dev: torch.device
) -> tuple[Tensor, Tensor]:
    """Compute & cache S_std-feasible (N=31) and infeasible (N=47) indices via OARs only."""
    key = (id(cohort), str(dev))
    if key in _HNSCC_IDX_CACHE:
        return _HNSCC_IDX_CACHE[key]
    g_std = standard_clinical_genome("1A_HNSCC_Pure")
    dp, tp, drp, mp = pack_genomes_padded([g_std])
    d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
    t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
    dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
    m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1)
    n_cases = cohort.s_by_oar["spinal_cord"].shape[0]
    feas = torch.ones((n_cases,), dtype=torch.bool, device=dev)
    for oid in _OPENKBP_OARS:
        sp = specs[("HNSCC", oid)]
        assert sp.td50_gy and sp.m_val and sp.n_val
        q = markov_lea_catcheside_cuda(
            d_t, t_t, dr_t, sp.t_half_o_h, mask=m_t, _validated=True
        ).q_eff_total
        nt, _, _ = eval_lkb_from_qeff_cuda(
            d_tot.unsqueeze(-1).unsqueeze(-1), q.unsqueeze(-1),
            cohort.s_by_oar[oid].to(dev).unsqueeze(0),
            cohort.v_by_oar[oid].to(dev).unsqueeze(0),
            sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
        )
        feas &= (nt.squeeze(0) <= sp.tau)
    idx31 = torch.nonzero(feas, as_tuple=False).reshape(-1)
    idx47 = torch.nonzero(~feas, as_tuple=False).reshape(-1)
    _HNSCC_IDX_CACHE[key] = (idx31, idx47)
    return idx31, idx47


@dataclass(frozen=True)
class CandidateSchedule:
    """Locked Phase 3 candidate schedule entry."""

    schedule_id: str
    site_config: str
    domain: str
    genome: ScheduleGenome
    source_tag: str
    pre_set_a_p_plus: float
    pre_set_a_log10_n: float


@dataclass(frozen=True)
class PosteriorEvalMatrix:
    """Evaluated [N_cand, N_draws] TCP/P+ and [N_cand] OAR/OTT metrics for one config."""

    config_id: str
    stratum: str
    tcp_eot: np.ndarray        # [N_cand, N_draws]
    p_plus_indep: np.ndarray   # [N_cand, N_draws]
    ott_days: np.ndarray       # [N_cand]
    oar_ntcps: dict[str, np.ndarray]  # oar_id -> [N_cand] (matched N=31 mean for HNSCC)
    is_feasible: np.ndarray    # [N_cand] bool
    n47_p_plus_mean: np.ndarray | None = None  # [N_cand, N_draws] for HNSCC


def load_locked_candidate_pools(
    lock_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, list[CandidateSchedule]], dict[str, int]]:
    """Verify Phase 3 artifacts against phase4a_input_lock.json & build pre-Set-A pools."""
    lock = load_phase4a_input_lock(lock_path)
    p3 = lock["phase3_inputs"]
    for k in ("tier1_pareto_seeds_parquet", "tier2_nsga3_pareto_fronts_parquet",
              "tier2_map_elites_summary_json"):
        p = REPO_ROOT / str(p3[k]["relpath"])
        if not p.is_file():
            raise RuntimeError(f"Missing Phase 3 input: {p}")
        raw_b = p.read_bytes()
        if p.suffix == ".json":
            raw_b = raw_b.replace(b"\r\n", b"\n")
        sha = hashlib.sha256(raw_b).hexdigest()
        if sha != str(p3[k]["sha256"]):
            raise RuntimeError(f"Phase 3 SHA-256 mismatch for {k}: {sha} != {p3[k]['sha256']}")

    t1 = pq.read_table(REPO_ROOT / str(p3["tier1_pareto_seeds_parquet"]["relpath"]))
    t2 = pq.read_table(REPO_ROOT / str(p3["tier2_nsga3_pareto_fronts_parquet"]["relpath"]))
    if int(t1.num_rows) != int(p3["tier1_pareto_seeds_parquet"]["row_count"]):
        raise RuntimeError("Tier 1 seed row count mismatch")
    if int(t2.num_rows) != int(p3["tier2_nsga3_pareto_fronts_parquet"]["row_count"]):
        raise RuntimeError("Tier 2 Pareto row count mismatch")

    by_cfg_pri: dict[str, dict[str, CandidateSchedule]] = {c: {} for c in CONFIG_SITE_MAP}
    exp_counts: dict[str, int] = {c: 0 for c in CONFIG_SITE_MAP}

    for tag, tbl in (("tier1", t1), ("tier2_nsga3", t2)):
        cols = {c: tbl.column(c).to_pylist() for c in (
            "schedule_id", "site_config", "domain", "p_plus_indep", "log10_n_surv", "payload_json"
        )}
        for i in range(int(tbl.num_rows)):
            cid = str(cols["site_config"][i])
            dom = str(cols["domain"][i])
            if dom != "primary_le_8Gy":
                exp_counts[cid] = exp_counts.get(cid, 0) + 1
                continue
            sid = str(cols["schedule_id"][i])
            pl = json.loads(str(cols["payload_json"][i]))
            g = genome_from_lists(pl["d"], pl["t"], pl["dr"])
            if float(np.max(g.doses)) > 8.0 + 1e-9:
                continue
            cand = CandidateSchedule(
                schedule_id=sid, site_config=cid, domain=dom, genome=g, source_tag=tag,
                pre_set_a_p_plus=float(cols["p_plus_indep"][i]),
                pre_set_a_log10_n=float(cols["log10_n_surv"][i]),
            )
            cur = by_cfg_pri[cid].get(sid)
            if cur is None or cand.pre_set_a_p_plus > cur.pre_set_a_p_plus:
                by_cfg_pri[cid][sid] = cand

    max_pool = int(lock["candidate_pool_rule"]["max_pool_per_config"])
    pools: dict[str, list[CandidateSchedule]] = {}
    for cid, d_map in by_cfg_pri.items():
        ranked = sorted(
            d_map.values(),
            key=lambda c: (-c.pre_set_a_p_plus, c.pre_set_a_log10_n, c.schedule_id),
        )
        pools[cid] = ranked[:max_pool]
    return lock, pools, exp_counts


@torch.inference_mode()
def evaluate_oar_and_ott_once(
    config_id: str,
    genomes: list[ScheduleGenome],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    stratum: str = "Moderate_Sparing",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate OAR NTCPs & OTT once per candidate schedule (independent of tumour draws)."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    dt = torch.float64
    site_id = CONFIG_SITE_MAP[config_id]
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    dp, tp, drp, mp = pack_genomes_padded(genomes)
    d_t = torch.tensor(dp, dtype=dt, device=dev)
    t_t = torch.tensor(tp, dtype=dt, device=dev)
    dr_t = torch.tensor(drp, dtype=dt, device=dev)
    m_t = torch.tensor(mp, dtype=torch.bool, device=dev)

    d_tot = (d_t * m_t.to(dt)).sum(dim=1)
    tau = torch.where(m_t & (d_t > 0), d_t / dr_t, torch.zeros_like(d_t))
    t_end = (t_t + tau).masked_fill(~m_t, 0.0).max(dim=1).values
    t0 = t_t.masked_fill(~m_t, 1e12).min(dim=1).values
    ott_days = ((t_end - t0) / 24.0).cpu().numpy()

    q_cache: dict[float, Tensor] = {}

    def _qeff(th: float) -> Tensor:
        if th not in q_cache:
            q_cache[th] = markov_lea_catcheside_cuda(
                d_t, t_t, dr_t, th, mask=m_t, _validated=True
            ).q_eff_total
        return q_cache[th]

    oar_ntcps: dict[str, np.ndarray] = {}
    feas = np.ones(len(genomes), dtype=bool)
    surv_prod_31: np.ndarray | None = None
    surv_prod_47: np.ndarray | None = None

    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        assert cohort is not None
        idx31, idx47 = _get_hnscc_n31_n47_indices(cohort, specs, dev)
        nt31_all: list[Tensor] = []
        nt47_all: list[Tensor] = []
        feas31 = torch.ones((len(genomes), idx31.shape[0]), dtype=torch.bool, device=dev)
        for oid in _OPENKBP_OARS:
            sp: OarModelSpec = specs[(site_id, oid)]
            assert sp.td50_gy and sp.m_val and sp.n_val
            nt, _, _ = eval_lkb_from_qeff_cuda(
                d_tot.unsqueeze(-1).unsqueeze(-1), _qeff(sp.t_half_o_h).unsqueeze(-1),
                cohort.s_by_oar[oid].to(dev).unsqueeze(0),
                cohort.v_by_oar[oid].to(dev).unsqueeze(0),
                sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
            )
            nt31, nt47 = nt[:, idx31], nt[:, idx47]
            nt31_all.append(nt31)
            nt47_all.append(nt47)
            feas31 &= (nt31 <= sp.tau)
            oar_ntcps[oid] = nt31.mean(dim=1).cpu().numpy()
        if config_id == "1B_HNSCC_Hybrid":
            tb = load_tier_b_dvhs(stratum)
            sp_d = specs[(site_id, "swallowing_spcm_sgl")]
            dysph = eval_christianen_logistic_cuda(
                d_t,
                torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=dt, device=dev),
                torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=dt, device=dev),
                torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=dt, device=dev),
                torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=dt, device=dev),
                m_t, eqd2_mode=False,
            )
            nt31_all.append(dysph.unsqueeze(-1).expand(-1, idx31.shape[0]))
            nt47_all.append(dysph.unsqueeze(-1).expand(-1, idx47.shape[0]))
            feas31 &= (dysph.unsqueeze(-1) <= sp_d.tau)
            oar_ntcps["swallowing_spcm_sgl"] = dysph.cpu().numpy()

        p31 = torch.ones_like(nt31_all[0])
        for nt in nt31_all:
            p31 *= (1.0 - nt)
        surv_prod_31 = p31.mean(dim=1).cpu().numpy()
        p47 = torch.ones_like(nt47_all[0])
        for nt in nt47_all:
            p47 *= (1.0 - nt)
        surv_prod_47 = p47.mean(dim=1).cpu().numpy()
        feas = feas31.all(dim=1).cpu().numpy()
    else:
        tb = load_tier_b_dvhs(stratum)
        surv = torch.ones(len(genomes), dtype=dt, device=dev)
        feas_t = torch.ones(len(genomes), dtype=torch.bool, device=dev)
        for oid, tb_k in _TIER_B_MAP[config_id]:
            sp = specs[(site_id, oid)]
            s_o = torch.tensor(tb[tb_k]["s_Ok"], dtype=dt, device=dev)
            v_o = torch.tensor(tb[tb_k]["v_Ok"], dtype=dt, device=dev)
            if sp.model_family == "LKB":
                assert sp.td50_gy and sp.m_val and sp.n_val
                nt, _, eqd2 = eval_lkb_from_qeff_cuda(
                    d_tot.unsqueeze(-1), _qeff(sp.t_half_o_h), s_o, v_o,
                    sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
                )
                if config_id == "3_PROSTATE" and oid == "femoral_head_worst":
                    feas_t &= (torch.where(eqd2 >= 50.0, v_o, 0.0).sum(dim=1) < 0.05)
                if config_id == "4_GBM" and oid == "optic_pathway":
                    feas_t &= (eqd2.max(dim=1).values <= 55.0)
            else:
                nt = eval_huang_logistic_cuda(d_t, s_o, v_o, mask=m_t)
            feas_t &= (nt <= sp.tau)
            surv *= (1.0 - nt)
            oar_ntcps[oid] = nt.cpu().numpy()
        surv_prod_31 = surv.cpu().numpy()
        feas = feas_t.cpu().numpy()

    return {
        "ott_days": ott_days, "oar_ntcps": oar_ntcps, "is_feasible": feas,
        "surv_prod": surv_prod_31, "surv_prod_n47": surv_prod_47,
        "d_t": d_t, "t_t": t_t, "dr_t": dr_t, "m_t": m_t,
    }


@torch.inference_mode()
def evaluate_candidates_posterior_cuda(
    config_id: str,
    genomes: list[ScheduleGenome],
    draws: dict[str, np.ndarray],
    *,
    cohort: OpenKbpHnsccCohort | None = None,
    stratum: str = "Moderate_Sparing",
    chunk_size: int = 16384,
    device: torch.device | None = None,
) -> PosteriorEvalMatrix:
    """Evaluate [N_cand, N_draws] via indexed batched-param NVRTC CUDA ODE."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    oar_res = evaluate_oar_and_ott_once(
        config_id, genomes, cohort=cohort, stratum=stratum, device=dev
    )
    site_id = CONFIG_SITE_MAP[config_id]
    base_kin = load_site_kinetics_dict()[site_id]
    n_cand = len(genomes)
    n_draws = int(draws["alpha_s"].shape[0])
    tcp_mat = np.zeros((n_cand, n_draws), dtype=np.float64)

    d_t, t_t, dr_t, m_t = oar_res["d_t"], oar_res["t_t"], oar_res["dr_t"], oar_res["m_t"]
    dr_t_dict = {k: torch.tensor(v, dtype=torch.float64, device=dev) for k, v in draws.items()}

    total = n_cand * n_draws
    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        flat_idx = torch.arange(start, end, device=dev, dtype=torch.long)
        c_idx = torch.div(flat_idx, n_draws, rounding_mode="floor")
        d_idx = flat_idx % n_draws
        ode = simulate_tumor_ode_batched_params_cuda(
            d_t, t_t, dr_t, m_t, c_idx, base_kin,
            n0=dr_t_dict["n0_default"][d_idx],
            alpha_s=dr_t_dict["alpha_s"][d_idx],
            rho_t_gy=dr_t_dict["rho_t_gy"][d_idx],
            t_k_h=dr_t_dict["t_k_h"][d_idx],
            t_eff_h=dr_t_dict["t_eff_h"][d_idx],
            t_half_t_h=dr_t_dict["t_half_t_h"][d_idx],
            oer_alpha=dr_t_dict["oer_alpha"][d_idx],
            oer_beta=dr_t_dict["oer_beta"][d_idx],
            f_s0=dr_t_dict["f_s0"][d_idx],
            f_r0=dr_t_dict["f_r0"][d_idx],
            f_h0=dr_t_dict["f_h0"][d_idx],
            dt_sub=0.25,
        )
        tcp_mat[c_idx.cpu().numpy(), d_idx.cpu().numpy()] = ode.tcp_eot.cpu().numpy()

    surv_prod = oar_res["surv_prod"][:, None]
    p_plus = tcp_mat * surv_prod
    n47_pp = (
        tcp_mat * oar_res["surv_prod_n47"][:, None]
        if oar_res["surv_prod_n47"] is not None else None
    )
    return PosteriorEvalMatrix(
        config_id=config_id, stratum=stratum, tcp_eot=tcp_mat, p_plus_indep=p_plus,
        ott_days=oar_res["ott_days"], oar_ntcps=oar_res["oar_ntcps"],
        is_feasible=oar_res["is_feasible"], n47_p_plus_mean=n47_pp,
    )
