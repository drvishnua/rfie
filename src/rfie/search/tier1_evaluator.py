"""Factorized GPU evaluator for all 282,320 Tier 1 schedules across 6 non-pooled configs."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from torch import Tensor

from rfie.config import REPO_ROOT
from rfie.ledger.schedule_vault import ScheduleRecord, ScheduleVault, canonical_schedule_id
from rfie.physics import (
    OarModelSpec,
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    load_tier_b_dvhs,
    markov_lea_catcheside_cuda,
    simulate_tumor_ode_cuda,
)
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort
from rfie.search.tier1_lattice import Tier1ScheduleSet

_ALL_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_STRATA: tuple[str, ...] = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")


def _lkb_cohort_ntcp(
    d_tot: Tensor, q_eff: Tensor, s_mat: Tensor, v_mat: Tensor, sp: OarModelSpec,
) -> tuple[Tensor, Tensor]:
    """Compute [B_c, M] LKB NTCP and [B_c, M, K] EQD2 for M geometries (e.g. M=78 or M=1)."""
    assert sp.td50_gy and sp.m_val and sp.n_val
    s = s_mat.unsqueeze(0)  # [1, M, K]
    v = v_mat.unsqueeze(0)
    bed = s * d_tot.unsqueeze(-1) + (s**2) * q_eff[:, None, None] / sp.rho_o_gy
    eqd2 = bed / (1.0 + 2.0 / sp.rho_o_gy)
    x_pos = torch.clamp(eqd2, min=0.0)
    x_max = x_pos.amax(dim=-1, keepdim=True)
    ratio = torch.where(x_max > 0.0, x_pos / torch.clamp(x_max, min=1e-30), 0.0)
    geud = x_max.squeeze(-1) * torch.pow(
        torch.sum(v * torch.pow(ratio, 1.0 / sp.n_val), dim=-1), sp.n_val
    )
    z = (geud - sp.td50_gy) / (sp.m_val * sp.td50_gy)
    return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0))), eqd2


def _lkb_single_geom(
    d_tot: Tensor, q_eff: Tensor, s_1d: Tensor, v_1d: Tensor, sp: OarModelSpec,
) -> tuple[Tensor, Tensor]:
    ntcp_2d, eqd2_3d = _lkb_cohort_ntcp(d_tot, q_eff, s_1d.unsqueeze(0), v_1d.unsqueeze(0), sp)
    return ntcp_2d[:, 0], eqd2_3d[:, 0, :]


def _pareto_indices(
    tcp: np.ndarray, ntcp: np.ndarray, ott: np.ndarray, feas: np.ndarray,
) -> list[int]:
    """Extract exact non-dominated indices (max TCP, min max_NTCP, min OTT) on feasible set."""
    f_idx = np.flatnonzero(feas)
    if f_idx.size == 0:
        return []
    order = np.lexsort((ott[f_idx], ntcp[f_idx], -tcp[f_idx]))
    sorted_idx = f_idx[order]
    front: list[int] = []
    f_ntcp: list[float] = []
    f_ott: list[float] = []
    for idx in sorted_idx:
        t_i, n_i, o_i = float(tcp[idx]), float(ntcp[idx]), float(ott[idx])
        dominated = False
        for k in range(len(front)):
            j = front[k]
            if float(tcp[j]) >= t_i and f_ntcp[k] <= n_i and f_ott[k] <= o_i and (
                float(tcp[j]) > t_i or f_ntcp[k] < n_i or f_ott[k] < o_i
            ):
                dominated = True
                break
        if not dominated:
            front.append(int(idx))
            f_ntcp.append(n_i)
            f_ott.append(o_i)
    return front


def evaluate_tier1_to_vault(
    t1_set: Tier1ScheduleSet,
    cohort: OpenKbpHnsccCohort,
    *,
    vault_dir: Path | None = None,
    chunk_size: int = 10_000,
    flush_every: int = 50_000,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate all 282,320 Tier 1 schedules across 6 configs & stream 100% into ScheduleVault."""
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.float64
    v_dir = vault_dir or (REPO_ROOT / "data" / "vault" / "phase3_tier1")
    proc = psutil.Process(os.getpid())
    peak_rss_mb = float(proc.memory_info().rss) / (1024.0**2)
    if dev.type == "cuda":
        _ = torch.zeros(1, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

    kin_dict = load_site_kinetics_dict()
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    dvhs_by_stratum = {st: load_tier_b_dvhs(st) for st in _STRATA}
    tb_mod = dvhs_by_stratum["Moderate_Sparing"]

    def _tb_t(st: str, key: str) -> tuple[Tensor, Tensor]:
        e = dvhs_by_stratum[st][key]
        return (
            torch.tensor(e["s_Ok"], dtype=dt, device=dev),
            torch.tensor(e["v_Ok"], dtype=dt, device=dev),
        )

    s_kbp = {o: cohort.s_by_oar[o].to(dtype=dt, device=dev) for o in _OPENKBP_OARS}
    v_kbp = {o: cohort.v_by_oar[o].to(dtype=dt, device=dev) for o in _OPENKBP_OARS}
    spcm_s, spcm_v = _tb_t("Moderate_Sparing", "HNSCC_HYBRID_swallowing_spcm")
    sgl_s, sgl_v = _tb_t("Moderate_Sparing", "HNSCC_HYBRID_swallowing_sgl")

    n_tot = t1_set.d_padded.shape[0]
    res_tcp = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_pplus = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_maxntcp = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_feas = {c: np.zeros(n_tot, dtype=bool) for c in _ALL_CONFIGS}
    stratum_feas_counts: dict[str, dict[str, int]] = {
        c: {st: 0 for st in _STRATA}
        for c in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM")
    }
    sched_ids_all: list[str] = [""] * n_tot

    t_eval0 = time.perf_counter()
    with torch.inference_mode(), ScheduleVault(v_dir, flush_every=flush_every) as vault:
        for start in range(0, n_tot, chunk_size):
            end = min(n_tot, start + chunk_size)
            d_c = torch.tensor(t1_set.d_padded[start:end], dtype=dt, device=dev)
            t_c = torch.tensor(t1_set.t_padded[start:end], dtype=dt, device=dev)
            dr_c = torch.tensor(t1_set.dr_padded[start:end], dtype=dt, device=dev)
            m_c = torch.tensor(t1_set.mask[start:end], dtype=torch.bool, device=dev)
            d_tot = torch.sum(torch.where(m_c, d_c, 0.0), dim=1, keepdim=True)

            tcp_site = {
                s: simulate_tumor_ode_cuda(
                    d_c, t_c, dr_c, kin_dict[s], mask=m_c, dt_sub=0.25
                ).tcp_eot
                for s in ("HNSCC", "NSCLC", "PROSTATE", "GBM")
            }
            q_th = {
                th: markov_lea_catcheside_cuda(
                    d_c, t_c, dr_c, th, m_c, _validated=True
                ).q_eff_total
                for th in (1.5, 2.0, 2.5, 3.5)
            }

            # --- 1A & 1B across all N=78 OpenKBP cases ---
            ntcp_kbp: dict[str, Tensor] = {}
            feas_kbp = torch.ones((end - start, 78), dtype=torch.bool, device=dev)
            for oid in _OPENKBP_OARS:
                sp = specs[("HNSCC", oid)]
                n_m, _ = _lkb_cohort_ntcp(d_tot, q_th[sp.t_half_o_h], s_kbp[oid], v_kbp[oid], sp)
                ntcp_kbp[oid] = n_m
                feas_kbp = feas_kbp & (n_m <= sp.tau)

            surv_kbp = torch.ones((end - start, 78), dtype=dt, device=dev)
            for n_m in ntcp_kbp.values():
                surv_kbp = surv_kbp * (1.0 - n_m)
            mean_oar_1a = torch.stack([v.mean(dim=1) for v in ntcp_kbp.values()], dim=1).amax(dim=1)
            res_tcp["1A_HNSCC_Pure"][start:end] = tcp_site["HNSCC"].cpu().numpy()
            p_1a = (tcp_site["HNSCC"].unsqueeze(1) * surv_kbp).mean(dim=1)
            res_pplus["1A_HNSCC_Pure"][start:end] = p_1a.cpu().numpy()
            res_maxntcp["1A_HNSCC_Pure"][start:end] = mean_oar_1a.cpu().numpy()
            res_feas["1A_HNSCC_Pure"][start:end] = feas_kbp.all(dim=1).cpu().numpy()

            dysph = eval_christianen_logistic_cuda(d_c, spcm_s, spcm_v, sgl_s, sgl_v, m_c)
            tau_dy = specs[("HNSCC", "swallowing_spcm_sgl")].tau
            feas_1b = feas_kbp & (dysph.unsqueeze(1) <= tau_dy)
            mean_oar_1b = torch.maximum(mean_oar_1a, dysph)
            res_tcp["1B_HNSCC_Hybrid"][start:end] = res_tcp["1A_HNSCC_Pure"][start:end]
            res_pplus["1B_HNSCC_Hybrid"][start:end] = (
                tcp_site["HNSCC"].unsqueeze(1) * surv_kbp * (1.0 - dysph.unsqueeze(1))
            ).mean(dim=1).cpu().numpy()
            res_maxntcp["1B_HNSCC_Hybrid"][start:end] = mean_oar_1b.cpu().numpy()
            res_feas["1B_HNSCC_Hybrid"][start:end] = feas_1b.all(dim=1).cpu().numpy()

            # --- Tier B configs across High / Moderate / Low_Sparing (Moderate -> Vault) ---
            for cid, site, oar_pairs in (
                ("2A_NSCLC_Belderbos_RT", "NSCLC", [
                    ("normal_lungs", "NSCLC_normal_lungs"),
                    ("esophagus_acute_rt_alone_belderbos2005", "NSCLC_esophagus_acute"),
                    ("spinal_cord", "NSCLC_spinal_cord"), ("pericardium", "NSCLC_pericardium"),
                ]),
                ("2B_NSCLC_Huang_CRT", "NSCLC", [
                    ("normal_lungs", "NSCLC_normal_lungs"),
                    ("esophagus_acute_crt_huang2012", "NSCLC_esophagus_acute"),
                    ("spinal_cord", "NSCLC_spinal_cord"), ("pericardium", "NSCLC_pericardium"),
                ]),
                ("3_PROSTATE", "PROSTATE", [
                    ("rectum", "PROSTATE_rectum"), ("urinary_bladder", "PROSTATE_urinary_bladder"),
                    ("femoral_head_worst", "PROSTATE_femoral_head_worst"),
                ]),
                ("4_GBM", "GBM", [
                    ("brainstem", "GBM_brainstem"), ("optic_pathway", "GBM_optic_pathway"),
                    ("normal_brain", "GBM_normal_brain"),
                ]),
            ):
                for st in _STRATA:
                    f_st = torch.ones((end - start,), dtype=torch.bool, device=dev)
                    nmap_st: dict[str, Tensor] = {}
                    for oid, dkey in oar_pairs:
                        sp = specs[(site, oid)]
                        so, vo = _tb_t(st, dkey)
                        if sp.model_family == "LKB":
                            no, eq_o = _lkb_single_geom(d_tot, q_th[sp.t_half_o_h], so, vo, sp)
                            if cid == "3_PROSTATE" and oid == "femoral_head_worst":
                                v_w = torch.where(eq_o >= 50.0, vo.unsqueeze(0), 0.0)
                                v50 = torch.sum(v_w, dim=-1)
                                f_st = f_st & (v50 < 0.05)
                            elif cid == "4_GBM" and oid == "optic_pathway":
                                f_st = f_st & (eq_o.amax(dim=-1) <= 55.0)
                        else:
                            no = eval_huang_logistic_cuda(d_c, so, vo, m_c)
                        nmap_st[oid] = no
                        f_st = f_st & (no <= sp.tau)
                    stratum_feas_counts[cid][st] += int(f_st.sum().item())
                    if st == "Moderate_Sparing":
                        surv_o = torch.ones((end - start,), dtype=dt, device=dev)
                        for no in nmap_st.values():
                            surv_o = surv_o * (1.0 - no)
                        res_tcp[cid][start:end] = tcp_site[site].cpu().numpy()
                        res_pplus[cid][start:end] = (tcp_site[site] * surv_o).cpu().numpy()
                        mx_ntcp = torch.stack(list(nmap_st.values()), dim=1).amax(dim=1)
                        res_maxntcp[cid][start:end] = mx_ntcp.cpu().numpy()
                        res_feas[cid][start:end] = f_st.cpu().numpy()

            # Precompute canonical ID + payload once per schedule, then stream 6 rows to Vault.
            for local_i in range(end - start):
                gi = start + local_i
                k = int(t1_set.n_active[gi])
                d_s = [round(float(x), 6) for x in t1_set.d_padded[gi, :k]]
                t_s = [round(float(x), 6) for x in t1_set.t_padded[gi, :k]]
                dr_s = [round(float(x), 4) for x in t1_set.dr_padded[gi, :k]]
                sid = canonical_schedule_id(d_s, t_s, dr_s)
                sched_ids_all[gi] = sid
                p_obj = {"d": d_s, "t": t_s, "dr": dr_s}
                p_json = json.dumps(p_obj, separators=(",", ":"), sort_keys=True)
                dom = "primary_le_8Gy" if bool(t1_set.is_primary[gi]) else "exploratory_gt_8Gy"
                ott_v, md_v = float(t1_set.ott_days[gi]), float(t1_set.max_dose_gy[gi])
                for cid in _ALL_CONFIGS:
                    is_f = bool(res_feas[cid][gi])
                    rej = "" if is_f else (
                        "NO_FEASIBLE_CANDIDATE_FOUND"
                        if cid == "2B_NSCLC_Huang_CRT"
                        else "CAP_EXCEEDED"
                    )
                    vault.append(ScheduleRecord(
                        schedule_id=sid, site_config=cid, lens="tier1_exhaustive", domain=dom,
                        n_active=k, ott_days=ott_v, max_dose_gy=md_v, is_feasible=is_f,
                        rejection_reason=rej, tcp_eot=float(res_tcp[cid][gi]),
                        p_plus_indep=float(res_pplus[cid][gi]),
                        max_oar_ntcp=float(res_maxntcp[cid][gi]),
                        payload_json=p_json,
                    ))
            peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))

        vault_summary = vault.query_summary()
        peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))

    elapsed_sec = time.perf_counter() - t_eval0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    )

    # Extract Primary & Exploratory Pareto fronts per config.
    pareto_summary: dict[str, Any] = {}
    for cid in _ALL_CONFIGS:
        prim_idx = _pareto_indices(
            res_tcp[cid], res_maxntcp[cid], t1_set.ott_days, res_feas[cid] & t1_set.is_primary
        )
        exp_idx = _pareto_indices(
            res_tcp[cid], res_maxntcp[cid], t1_set.ott_days, res_feas[cid] & (~t1_set.is_primary)
        )
        all_feas_n = int(res_feas[cid].sum())
        prim_feas_n = int((res_feas[cid] & t1_set.is_primary).sum())
        exp_feas_n = int((res_feas[cid] & (~t1_set.is_primary)).sum())
        best_p_idx = (
            int(np.argmax(np.where(res_feas[cid], res_pplus[cid], -1.0)))
            if all_feas_n > 0
            else -1
        )
        champ = None
        if best_p_idx >= 0:
            k_b = int(t1_set.n_active[best_p_idx])
            c_dom = (
                "primary_le_8Gy" if bool(t1_set.is_primary[best_p_idx]) else "exploratory_gt_8Gy"
            )
            champ = {
                "schedule_id": sched_ids_all[best_p_idx],
                "domain": c_dom,
                "n_active": k_b, "ott_days": round(float(t1_set.ott_days[best_p_idx]), 4),
                "max_dose_gy": float(t1_set.max_dose_gy[best_p_idx]),
                "tcp_eot": round(float(res_tcp[cid][best_p_idx]), 6),
                "p_plus_indep": round(float(res_pplus[cid][best_p_idx]), 6),
                "max_oar_ntcp": round(float(res_maxntcp[cid][best_p_idx]), 6),
            }
        pareto_summary[cid] = {
            "total_evaluated": n_tot, "feasible_total": all_feas_n,
            "feasible_primary": prim_feas_n, "feasible_exploratory": exp_feas_n,
            "pareto_front_primary_count": len(prim_idx),
            "pareto_front_exploratory_count": len(exp_idx),
            "top_p_plus_champion": champ,
            "strata_feasible_counts": stratum_feas_counts.get(cid),
        }

    return {
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_vram_gb": round(peak_vram_gb, 6),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "vault_dir": str(v_dir),
        "vault_summary": vault_summary,
        "configs": pareto_summary,
        "tb_mod_keys": list(tb_mod.keys()),
    }
