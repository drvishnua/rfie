"""Factorized GPU evaluator for all 282,320 Tier 1 schedules across 6 non-pooled configs."""

from __future__ import annotations

import json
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
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    load_tier_b_dvhs,
    markov_lea_catcheside_cuda,
    simulate_tumor_ode_cuda,
)
from rfie.search.arm0_and_lens2 import (
    _OPENKBP_OARS,
    OpenKbpHnsccCohort,
    compute_s_std_n31_n47_indices,
)
from rfie.search.pareto_utils import build_pareto_summary_and_seeds
from rfie.search.tier1_lattice import Tier1ScheduleSet

_ALL_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_STRATA: tuple[str, ...] = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
_CONFIG_NOARS: dict[str, int] = {
    "1A_HNSCC_Pure": 4, "1B_HNSCC_Hybrid": 5, "2A_NSCLC_Belderbos_RT": 4,
    "2B_NSCLC_Huang_CRT": 4, "3_PROSTATE": 3, "4_GBM": 3,
}


def _lkb_cohort_ntcp(
    d_tot: Tensor, q_eff: Tensor, s_mat: Tensor, v_mat: Tensor, sp: OarModelSpec,
) -> tuple[Tensor, Tensor]:
    """Delegate [B_c, M] LKB NTCP and [B_c, M, K] EQD2 to single-owner ntcp_cuda."""
    assert sp.td50_gy and sp.m_val and sp.n_val
    ntcp, _, eqd2 = eval_lkb_from_qeff_cuda(
        d_tot.unsqueeze(-1), q_eff.unsqueeze(-1),
        s_mat.unsqueeze(0), v_mat.unsqueeze(0),
        sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
    )
    return ntcp, eqd2


def _lkb_single_geom(
    d_tot: Tensor, q_eff: Tensor, s_1d: Tensor, v_1d: Tensor, sp: OarModelSpec,
) -> tuple[Tensor, Tensor]:
    assert sp.td50_gy and sp.m_val and sp.n_val
    ntcp, _, eqd2 = eval_lkb_from_qeff_cuda(
        d_tot, q_eff, s_1d, v_1d, sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy
    )
    return ntcp, eqd2


def evaluate_tier1_to_vault(
    t1_set: Tier1ScheduleSet,
    cohort: OpenKbpHnsccCohort,
    *,
    vault_dir: Path | None = None,
    seeds_out_path: Path | None = None,
    chunk_size: int = 10_000,
    flush_every: int = 50_000,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate all Tier 1 schedules across 6 configs & stream 100% into ScheduleVault."""
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.float64
    v_dir = vault_dir or (REPO_ROOT / "data" / "vault" / "phase3_tier1")
    s_path = seeds_out_path or (REPO_ROOT / "results" / "phase3" / "tier1_pareto_seeds.parquet")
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
    pt139_idx = (
        cohort.case_ids.index("pt_139")
        if "pt_139" in cohort.case_ids
        else cohort.median_case_idx
    )
    spcm_s, spcm_v = _tb_t("Moderate_Sparing", "HNSCC_HYBRID_swallowing_spcm")
    sgl_s, sgl_v = _tb_t("Moderate_Sparing", "HNSCC_HYBRID_swallowing_sgl")

    n_tot = t1_set.d_padded.shape[0]
    res_tcp = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_log10_n = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_pplus = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_maxntcp = {c: np.zeros(n_tot, dtype=np.float64) for c in _ALL_CONFIGS}
    res_oars = {c: np.zeros((n_tot, _CONFIG_NOARS[c]), dtype=np.float64) for c in _ALL_CONFIGS}
    res_feas = {c: np.zeros(n_tot, dtype=bool) for c in _ALL_CONFIGS}
    _hn_cfgs = ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid")
    hnscc_feas_frac78 = {c: np.zeros(n_tot, dtype=np.float64) for c in _hn_cfgs}
    hnscc_feas_all78 = {c: np.zeros(n_tot, dtype=bool) for c in _hn_cfgs}
    hnscc_feas_cmean = {c: np.zeros(n_tot, dtype=bool) for c in _hn_cfgs}
    hnscc_feas_pt139 = {c: np.zeros(n_tot, dtype=bool) for c in _hn_cfgs}
    hnscc_feas_frac47 = {c: np.zeros(n_tot, dtype=np.float64) for c in _hn_cfgs}
    hnscc_pplus_n47 = {c: np.zeros(n_tot, dtype=np.float64) for c in _hn_cfgs}
    n31_idx, n47_idx = compute_s_std_n31_n47_indices(cohort, specs, dev)
    stratum_feas_counts: dict[str, dict[str, int]] = {
        c: {st: 0 for st in _STRATA}
        for c in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM")
    }
    sched_ids_all: list[str] = [""] * n_tot
    base_json_all: list[dict[str, Any]] = [{} for _ in range(n_tot)]

    t_eval0 = time.perf_counter()
    with torch.inference_mode(), ScheduleVault(v_dir, flush_every=flush_every) as vault:
        for start in range(0, n_tot, chunk_size):
            end = min(n_tot, start + chunk_size)
            d_c = torch.tensor(t1_set.d_padded[start:end], dtype=dt, device=dev)
            t_c = torch.tensor(t1_set.t_padded[start:end], dtype=dt, device=dev)
            dr_c = torch.tensor(t1_set.dr_padded[start:end], dtype=dt, device=dev)
            m_c = torch.tensor(t1_set.mask[start:end], dtype=torch.bool, device=dev)
            d_tot = torch.sum(torch.where(m_c, d_c, 0.0), dim=1, keepdim=True)

            ode_site = {
                s: simulate_tumor_ode_cuda(d_c, t_c, dr_c, kin_dict[s], mask=m_c, dt_sub=0.25)
                for s in ("HNSCC", "NSCLC", "PROSTATE", "GBM")
            }
            log10_site = {
                s: torch.log10(torch.clamp(ode_site[s].n_surv, min=1e-300))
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
            n_kbp = cohort.s_by_oar["spinal_cord"].shape[0]
            feas_kbp = torch.ones((end - start, n_kbp), dtype=torch.bool, device=dev)
            feas_cmean_1a = torch.ones((end - start,), dtype=torch.bool, device=dev)
            for oid in _OPENKBP_OARS:
                sp = specs[("HNSCC", oid)]
                n_m, _ = _lkb_cohort_ntcp(d_tot, q_th[sp.t_half_o_h], s_kbp[oid], v_kbp[oid], sp)
                ntcp_kbp[oid] = n_m
                feas_kbp = feas_kbp & (n_m <= sp.tau)
                feas_cmean_1a = feas_cmean_1a & (n_m.mean(dim=1) <= sp.tau)

            surv_kbp = torch.ones_like(feas_kbp, dtype=dt)
            for n_m in ntcp_kbp.values():
                surv_kbp = surv_kbp * (1.0 - n_m)
            oars_1a_n31 = torch.stack(
                [ntcp_kbp[o][:, n31_idx].mean(dim=1) for o in _OPENKBP_OARS], dim=1
            )
            tcp_hn, l10_hn = ode_site["HNSCC"].tcp_eot, log10_site["HNSCC"].cpu().numpy()
            dysph = eval_christianen_logistic_cuda(d_c, spcm_s, spcm_v, sgl_s, sgl_v, m_c)
            tau_dy = specs[("HNSCC", "swallowing_spcm_sgl")].tau
            feas_1b = feas_kbp & (dysph.unsqueeze(1) <= tau_dy)
            oars_1b_n31 = torch.cat([oars_1a_n31, dysph.unsqueeze(1)], dim=1)
            d_ones = torch.ones((end - start, 1), dtype=dt, device=dev)
            for hcfg, f_mat, o_mat, d_mult, cm_ok in (
                ("1A_HNSCC_Pure", feas_kbp, oars_1a_n31, d_ones, feas_cmean_1a),
                (
                    "1B_HNSCC_Hybrid", feas_1b, oars_1b_n31,
                    (1.0 - dysph.unsqueeze(1)), feas_cmean_1a & (dysph <= tau_dy),
                ),
            ):
                res_tcp[hcfg][start:end] = tcp_hn.cpu().numpy()
                res_log10_n[hcfg][start:end] = l10_hn
                res_pplus[hcfg][start:end] = (
                    (tcp_hn.unsqueeze(1) * surv_kbp[:, n31_idx] * d_mult).mean(dim=1).cpu().numpy()
                )
                res_maxntcp[hcfg][start:end] = o_mat.amax(dim=1).cpu().numpy()
                res_oars[hcfg][start:end] = o_mat.cpu().numpy()
                res_feas[hcfg][start:end] = f_mat[:, n31_idx].all(dim=1).cpu().numpy()
                hnscc_feas_pt139[hcfg][start:end] = f_mat[:, pt139_idx].cpu().numpy()
                hnscc_feas_frac78[hcfg][start:end] = f_mat.to(dtype=dt).mean(dim=1).cpu().numpy()
                hnscc_feas_all78[hcfg][start:end] = f_mat.all(dim=1).cpu().numpy()
                hnscc_feas_cmean[hcfg][start:end] = cm_ok.cpu().numpy()
                if n47_idx.numel() > 0:
                    hnscc_feas_frac47[hcfg][start:end] = (
                        f_mat[:, n47_idx].to(dtype=dt).mean(dim=1).cpu().numpy()
                    )
                    hnscc_pplus_n47[hcfg][start:end] = (
                        (tcp_hn.unsqueeze(1) * surv_kbp[:, n47_idx] * d_mult)
                        .mean(dim=1).cpu().numpy()
                    )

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
                        o_mat = torch.stack([nmap_st[oid] for oid, _ in oar_pairs], dim=1)
                        res_tcp[cid][start:end] = ode_site[site].tcp_eot.cpu().numpy()
                        res_log10_n[cid][start:end] = log10_site[site].cpu().numpy()
                        res_pplus[cid][start:end] = (ode_site[site].tcp_eot * surv_o).cpu().numpy()
                        res_maxntcp[cid][start:end] = o_mat.amax(dim=1).cpu().numpy()
                        res_oars[cid][start:end] = o_mat.cpu().numpy()
                        res_feas[cid][start:end] = f_st.cpu().numpy()

            for local_i in range(end - start):
                gi = start + local_i
                k = int(t1_set.n_active[gi])
                d_s = [round(float(x), 6) for x in t1_set.d_padded[gi, :k]]
                t_s = [round(float(x), 6) for x in t1_set.t_padded[gi, :k]]
                dr_s = [round(float(x), 4) for x in t1_set.dr_padded[gi, :k]]
                sid = canonical_schedule_id(d_s, t_s, dr_s)
                sched_ids_all[gi] = sid
                base_obj: dict[str, Any] = {"d": d_s, "t": t_s, "dr": dr_s}
                base_json_all[gi] = base_obj
                dom = "primary_le_8Gy" if bool(t1_set.is_primary[gi]) else "exploratory_gt_8Gy"
                ott_v, md_v = float(t1_set.ott_days[gi]), float(t1_set.max_dose_gy[gi])
                for cid in _ALL_CONFIGS:
                    is_f = bool(res_feas[cid][gi])
                    rej = "" if is_f else (
                        "NO_FEASIBLE_CANDIDATE_FOUND"
                        if cid == "2B_NSCLC_Huang_CRT"
                        else "CAP_EXCEEDED"
                    )
                    p_obj: dict[str, Any] = dict(base_obj)
                    p_obj["log10_n_surv"] = round(float(res_log10_n[cid][gi]), 6)
                    if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
                        p_obj["is_feasible_n31_matched"] = is_f
                        p_obj["feasible_frac_47"] = round(float(hnscc_feas_frac47[cid][gi]), 6)
                        p_obj["p_plus_indep_n47_mean"] = round(float(hnscc_pplus_n47[cid][gi]), 6)
                        p_obj["feasible_frac_78"] = round(float(hnscc_feas_frac78[cid][gi]), 6)
                        p_obj["is_feasible_pt139"] = bool(hnscc_feas_pt139[cid][gi])
                        p_obj["is_feasible_all78"] = bool(hnscc_feas_all78[cid][gi])
                        p_obj["is_feasible_cohort_mean"] = bool(hnscc_feas_cmean[cid][gi])
                    vault.append(ScheduleRecord(
                        schedule_id=sid, site_config=cid, lens="tier1_exhaustive", domain=dom,
                        n_active=k, ott_days=ott_v, max_dose_gy=md_v, is_feasible=is_f,
                        rejection_reason=rej, tcp_eot=float(res_tcp[cid][gi]),
                        p_plus_indep=float(res_pplus[cid][gi]),
                        max_oar_ntcp=float(res_maxntcp[cid][gi]),
                        payload_json=json.dumps(p_obj, separators=(",", ":"), sort_keys=True),
                    ))
            peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))

        vault_summary = vault.query_summary()
        vault_committed_manifest = vault.export_committed_manifest()
        vault_run_id = vault._run_id
        peak_rss_mb = max(peak_rss_mb, float(proc.memory_info().rss) / (1024.0**2))

    elapsed_sec = time.perf_counter() - t_eval0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    )

    pareto_summary, n_seeds = build_pareto_summary_and_seeds(
        configs=_ALL_CONFIGS, n_active=t1_set.n_active, ott_days=t1_set.ott_days,
        max_dose_gy=t1_set.max_dose_gy, is_primary=t1_set.is_primary, sched_ids_all=sched_ids_all,
        base_json_all=base_json_all, res_tcp=res_tcp, res_log10_n=res_log10_n,
        res_pplus=res_pplus, res_maxntcp=res_maxntcp, res_oars=res_oars, res_feas=res_feas,
        hnscc_feas_frac78=hnscc_feas_frac78, hnscc_feas_all78=hnscc_feas_all78,
        hnscc_feas_cmean=hnscc_feas_cmean, hnscc_feas_pt139=hnscc_feas_pt139,
        hnscc_feas_frac47=hnscc_feas_frac47, hnscc_pplus_n47=hnscc_pplus_n47,
        stratum_feas_counts=stratum_feas_counts, seeds_out_path=s_path,
    )
    return {
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_vram_gb": round(peak_vram_gb, 6),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "vault_dir": (
            v_dir.relative_to(REPO_ROOT).as_posix()
            if v_dir.is_relative_to(REPO_ROOT) else str(v_dir)
        ),
        "pareto_seeds_path": (
            s_path.relative_to(REPO_ROOT).as_posix()
            if s_path.is_relative_to(REPO_ROOT) else str(s_path)
        ),
        "pareto_seeds_count": n_seeds,
        "vault_summary": vault_summary,
        "vault_run_id": vault_run_id,
        "vault_committed_manifest": vault_committed_manifest,
        "configs": pareto_summary,
        "tb_mod_keys": list(tb_mod.keys()),
    }
