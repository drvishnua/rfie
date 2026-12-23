"""Level 2 unified non-pooled cohort loader (OpenKBP + real MSKCC PortPy.AI + GBM synth)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from torch import Tensor

from rfie.config import MANIFEST_DIR, REPO_ROOT
from rfie.physics.ntcp_cuda import OarModelSpec, load_ntcp_registry_specs, load_tier_b_dvhs
from rfie.physics.tumor_ode_cuda import SiteKineticsParams, load_site_kinetics_dict
from rfie.search.arm0_and_lens2 import load_openkbp_hnscc_cohort

ALL_L2_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure",
    "1B_HNSCC_Hybrid",
    "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT",
    "3_PROSTATE",
    "4_GBM",
)

_SITE_OF_CFG: dict[str, str] = {
    "1A_HNSCC_Pure": "HNSCC",
    "1B_HNSCC_Hybrid": "HNSCC",
    "2A_NSCLC_Belderbos_RT": "NSCLC",
    "2B_NSCLC_Huang_CRT": "NSCLC",
    "3_PROSTATE": "PROSTATE",
    "4_GBM": "GBM",
}

_STD_SPEC: dict[str, tuple[int, float, float]] = {
    "1A_HNSCC_Pure": (35, 2.0, 24.0),
    "1B_HNSCC_Hybrid": (35, 2.0, 24.0),
    "2A_NSCLC_Belderbos_RT": (30, 2.0, 24.0),
    "2B_NSCLC_Huang_CRT": (30, 2.0, 24.0),
    "3_PROSTATE": (39, 2.0, 24.0),
    "4_GBM": (30, 2.0, 24.0),
}

_PROCESSED_L2 = REPO_ROOT / "data" / "processed" / "level2"
_PORTPY_NSCLC_PQ = _PROCESSED_L2 / "portpy_nsclc_20bin_dvhs.parquet"
_PORTPY_PROSTATE_PQ = _PROCESSED_L2 / "portpy_prostate_20bin_dvhs.parquet"
_SYNTH_BODY_VOL_CC = 61800.0


@dataclass(frozen=True)
class L2Cohort:
    """Strictly non-pooled Level 2 cohort packaged on the target torch device."""

    config_id: str
    site_id: str
    data_source: str
    n_patients: int
    n_std: int
    d_std_gy: float
    gap_std_h: float
    kinetics: SiteKineticsParams
    oar_specs: tuple[OarModelSpec, ...]
    s_bins: dict[str, Tensor]          # oid -> [N, 20]
    v_bins: dict[str, Tensor]          # oid -> [N, 20]
    spcm_s: Tensor | None              # [1, 20] for 1B
    spcm_v: Tensor | None
    sgl_s: Tensor | None
    sgl_v: Tensor | None
    body_volume_cc: Tensor | None      # [N] for real PortPy.AI
    mbd_ratio: Tensor | None           # [N] for real PortPy.AI
    mld_ratio: Tensor | None           # [N] for real PortPy.AI NSCLC
    mhd_ratio: Tensor | None           # [N] for real PortPy.AI NSCLC
    patient_ids: tuple[str, ...]
    infeasible_archived_count: int = 0


def _specs_for_config(config_id: str) -> tuple[OarModelSpec, ...]:
    site = _SITE_OF_CFG[config_id]
    all_s = [s for s in load_ntcp_registry_specs() if s.site_id == site]
    if config_id == "1A_HNSCC_Pure":
        return tuple(s for s in all_s if s.organ_id != "swallowing_spcm_sgl")
    if config_id == "1B_HNSCC_Hybrid":
        return tuple(all_s)
    if config_id == "2A_NSCLC_Belderbos_RT":
        return tuple(s for s in all_s if "huang" not in s.organ_id.lower())
    if config_id == "2B_NSCLC_Huang_CRT":
        return tuple(s for s in all_s if "belderbos" not in s.organ_id.lower())
    return tuple(all_s)


def _validate_kinetics_vs_option_b(site: str, kin: SiteKineticsParams) -> None:
    """Assert active tumor_kinetics_priors match validated_radiobiology_sources.csv."""
    vpath = MANIFEST_DIR / "option_b" / "validated_radiobiology_sources.csv"
    if not vpath.is_file():
        return
    with vpath.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["scope"] != site:
                continue
            val = float(r["nominal_anchor_value"])
            if r["param_id"] == f"{site}_rho_T":
                assert abs(kin.rho_t_gy - val) < 1e-6
            elif r["param_id"] == f"{site}_T_k":
                assert abs(kin.t_k_h - val * 24.0) < 1e-6
            elif r["param_id"] == f"{site}_T_eff":
                assert abs(kin.t_eff_h - val * 24.0) < 1e-6


def _load_portpy_site(
    config_id: str,
    specs: tuple[OarModelSpec, ...],
    device: torch.device,
    *,
    s_std_feasible_only: bool = True,
) -> tuple[
    dict[str, Tensor], dict[str, Tensor], Tensor, Tensor,
    Tensor | None, Tensor | None, tuple[str, ...], int,
]:
    """Load real MSKCC PortPy.AI 20-bin DVHs and whole-body CT metrics."""
    is_nsclc = config_id.startswith("2")
    pq = _PORTPY_NSCLC_PQ if is_nsclc else _PORTPY_PROSTATE_PQ
    df = pd.read_parquet(pq)
    pats_all = sorted(df["patient_id"].unique().tolist())
    oids = [s.organ_id for s in specs]

    by_pat: dict[str, dict[str, Any]] = {}
    for pid, grp in df.groupby("patient_id"):
        g_map = {str(r["organ_id"]): r for _, r in grp.iterrows()}
        if not all(o in g_map for o in oids):
            continue
        r0 = next(iter(g_map.values()))
        by_pat[str(pid)] = {
            "g_map": g_map,
            "body_vol": float(r0["body_volume_cc"]),
            "mbd": float(r0["mean_body_dose_ratio"]),
            "mld": float(r0["mean_lung_dose_ratio"]) if is_nsclc else 0.0,
            "mhd": float(r0["mean_heart_dose_ratio"]) if is_nsclc else 0.0,
        }

    # Verify exact weekday Markov Lea-Catcheside S_std feasibility (F-14)
    from rfie.physics.ntcp_cuda import eval_huang_logistic_cuda, eval_lkb_from_qeff_cuda

    n_std, d_std, _ = _STD_SPEC[config_id]
    d_std_t = torch.full((1, n_std), d_std, dtype=torch.float64, device=device)
    kept: list[str] = []
    arch_cnt = 0
    for pid in pats_all:
        if pid not in by_pat:
            continue
        ok = True
        if s_std_feasible_only:
            for sp in specs:
                r = by_pat[pid]["g_map"][sp.organ_id]
                st = torch.tensor(np.asarray(r["s_Ok"], dtype=np.float64), device=device).unsqueeze(0)  # noqa: E501
                vt = torch.tensor(np.asarray(r["v_Ok"], dtype=np.float64), device=device).unsqueeze(0)  # noqa: E501
                if sp.model_family == "LKB":
                    d_tot_t, q_eff_t = _std_markov_qeff(n_std, d_std, sp.t_half_o_h, device)
                    nt, _, _ = eval_lkb_from_qeff_cuda(
                        d_tot_t, q_eff_t,
                        st, vt, float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
                        float(sp.n_val or 1.0), float(sp.rho_o_gy),
                    )
                else:
                    nt = eval_huang_logistic_cuda(
                        d_std_t, st, vt, con_chemo=1.0,
                        intercept=float(sp.logistic_intercept or -3.13),
                        beta_med=float(sp.logistic_beta1 or 0.0688),
                        beta_chemo=float(sp.logistic_beta2 or 1.50),
                    )
                if float(nt.item()) > sp.tau + 1e-12:
                    ok = False
                    break
        if ok:
            kept.append(pid)
        else:
            arch_cnt += 1

    s_bins: dict[str, Tensor] = {}
    v_bins: dict[str, Tensor] = {}
    for oid in oids:
        s_bins[oid] = torch.tensor(
            np.stack([np.asarray(by_pat[p]["g_map"][oid]["s_Ok"], dtype=np.float64) for p in kept]),
            dtype=torch.float64, device=device,
        )
        v_bins[oid] = torch.tensor(
            np.stack([np.asarray(by_pat[p]["g_map"][oid]["v_Ok"], dtype=np.float64) for p in kept]),
            dtype=torch.float64, device=device,
        )
    bvol = torch.tensor([by_pat[p]["body_vol"] for p in kept], dtype=torch.float64, device=device)
    mbd = torch.tensor([by_pat[p]["mbd"] for p in kept], dtype=torch.float64, device=device)
    mld = (
        torch.tensor([by_pat[p]["mld"] for p in kept], dtype=torch.float64, device=device)
        if is_nsclc else None
    )
    mhd = (
        torch.tensor([by_pat[p]["mhd"] for p in kept], dtype=torch.float64, device=device)
        if is_nsclc else None
    )
    return s_bins, v_bins, bvol, mbd, mld, mhd, tuple(kept), arch_cnt


def _std_markov_qeff(
    n_std: int, d_std: float, t_half_o_h: float, device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Exact weekday standard-course (360 Gy/h) Markov Lea-Catcheside D_tot & Q_eff (F-14)."""
    from rfie.physics.repair_cuda import markov_lea_catcheside_cuda

    d_t = torch.full((1, n_std), d_std, dtype=torch.float64, device=device)
    t_t = torch.tensor(
        [[float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(n_std)]],
        dtype=torch.float64, device=device,
    )
    dr_t = torch.full((1, n_std), 360.0, dtype=torch.float64, device=device)
    m_t = torch.ones((1, n_std), dtype=torch.bool, device=device)
    rep = markov_lea_catcheside_cuda(d_t, t_t, dr_t, t_half_o_h, m_t)
    return d_t.sum(dim=1, keepdim=True), rep.q_eff_total


def load_l2_cohort(
    config_id: str,
    device: torch.device | None = None,
    *,
    matched_hnscc_only: bool = True,
) -> L2Cohort:
    """Load one strictly non-pooled Level 2 cohort onto device."""
    if config_id not in ALL_L2_CONFIGS:
        raise ValueError(f"Unknown Level 2 config_id: {config_id}")
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    site = _SITE_OF_CFG[config_id]
    kin = load_site_kinetics_dict()[site]
    _validate_kinetics_vs_option_b(site, kin)
    specs = _specs_for_config(config_id)
    n_std, d_std, gap_std = _STD_SPEC[config_id]

    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        okbp = load_openkbp_hnscc_cohort(device=dev)
        # Keep strictly S_std-feasible N=31 matched cohort when matched_hnscc_only=True
        keep_idx = list(range(len(okbp.case_ids)))
        if matched_hnscc_only:
            from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda

            h_specs = [sp for sp in specs if sp.model_family == "LKB"]
            keep_idx = []
            for pi in range(len(okbp.case_ids)):
                ok_p = True
                for sp in h_specs:
                    d_tot_t, q_eff_t = _std_markov_qeff(n_std, d_std, sp.t_half_o_h, dev)
                    nt, _, _ = eval_lkb_from_qeff_cuda(
                        d_tot_t, q_eff_t,
                        okbp.s_by_oar[sp.organ_id][pi : pi + 1].to(dtype=torch.float64, device=dev),
                        okbp.v_by_oar[sp.organ_id][pi : pi + 1].to(dtype=torch.float64, device=dev),
                        float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
                        float(sp.n_val or 1.0), float(sp.rho_o_gy),
                    )
                    if float(nt.item()) > sp.tau + 1e-12:
                        ok_p = False
                        break
                if ok_p:
                    keep_idx.append(pi)
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=dev)
        s_bins = {k: v.to(dtype=torch.float64, device=dev)[idx_t] for k, v in okbp.s_by_oar.items()}
        v_bins = {k: v.to(dtype=torch.float64, device=dev)[idx_t] for k, v in okbp.v_by_oar.items()}
        kept_ids = tuple(okbp.case_ids[i] for i in keep_idx)
        spcm_s = spcm_v = sgl_s = sgl_v = None
        if config_id == "1B_HNSCC_Hybrid":
            tb = load_tier_b_dvhs("Moderate_Sparing")
            spcm_s = torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64, device=dev).unsqueeze(0)  # noqa: E501
            spcm_v = torch.tensor(tb["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64, device=dev).unsqueeze(0)  # noqa: E501
            sgl_s = torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64, device=dev).unsqueeze(0)  # noqa: E501
            sgl_v = torch.tensor(tb["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64, device=dev).unsqueeze(0)  # noqa: E501
        return L2Cohort(
            config_id=config_id, site_id=site,
            data_source=f"OpenKBP_matched_N{len(kept_ids)}" if matched_hnscc_only else f"OpenKBP_complete_N{len(kept_ids)}",  # noqa: E501
            n_patients=len(kept_ids), n_std=n_std, d_std_gy=d_std, gap_std_h=gap_std,
            kinetics=kin, oar_specs=specs, s_bins=s_bins, v_bins=v_bins,
            spcm_s=spcm_s, spcm_v=spcm_v, sgl_s=sgl_s, sgl_v=sgl_v,
            body_volume_cc=None, mbd_ratio=None, mld_ratio=None, mhd_ratio=None,
            patient_ids=kept_ids,
        )

    if config_id in ("2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE"):
        s_bins, v_bins, bvol, mbd, mld, mhd, pids, arch = _load_portpy_site(
            config_id, specs, dev, s_std_feasible_only=True
        )
        return L2Cohort(
            config_id=config_id, site_id=site,
            data_source=f"PortPy_AI_MSKCC_real_N{len(pids)}",
            n_patients=len(pids), n_std=n_std, d_std_gy=d_std, gap_std_h=gap_std,
            kinetics=kin, oar_specs=specs, s_bins=s_bins, v_bins=v_bins,
            spcm_s=None, spcm_v=None, sgl_s=None, sgl_v=None,
            body_volume_cc=bvol, mbd_ratio=mbd, mld_ratio=mld, mhd_ratio=mhd,
            patient_ids=pids, infeasible_archived_count=arch,
        )

    # 4_GBM: transparently synthetic 3-tier archetypes (zero unrestricted public RTDOSE)
    s_bins = {}
    v_bins = {}
    strata = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
    tb_all = [load_tier_b_dvhs(st) for st in strata]
    for sp in specs:
        key = f"GBM_{sp.organ_id}"
        s_bins[sp.organ_id] = torch.tensor(
            np.stack([t[key]["s_Ok"] for t in tb_all]), dtype=torch.float64, device=dev
        )
        v_bins[sp.organ_id] = torch.tensor(
            np.stack([t[key]["v_Ok"] for t in tb_all]), dtype=torch.float64, device=dev
        )
    return L2Cohort(
        config_id=config_id, site_id=site, data_source="Synthetic_3tier_no_public_GBM_RTDOSE",
        n_patients=3, n_std=n_std, d_std_gy=d_std, gap_std_h=gap_std,
        kinetics=kin, oar_specs=specs, s_bins=s_bins, v_bins=v_bins,
        spcm_s=None, spcm_v=None, sgl_s=None, sgl_v=None,
        body_volume_cc=None, mbd_ratio=None, mld_ratio=None, mhd_ratio=None,
        patient_ids=("GBM_High_Sparing", "GBM_Moderate_Sparing", "GBM_Low_Sparing"),
    )
