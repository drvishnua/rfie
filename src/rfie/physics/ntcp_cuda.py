"""Vectorized OAR NTCP (LKB, Christianen, Huang), non-pooled P+_indep, and W_95/5 helpers."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rfie.config import MANIFEST_DIR
from rfie.physics.repair_cuda import (
    markov_lea_catcheside_cuda,
    scale_q_eff_bins,
    validate_schedule_tensors,
)


@dataclass(frozen=True)
class OarModelSpec:
    """Frozen OAR NTCP model specification loaded from clinical_ntcp_registry.csv."""

    site_id: str
    mode_scope: str
    organ_id: str
    model_family: str
    td50_gy: float | None
    m_val: float | None
    n_val: float | None
    logistic_intercept: float | None
    logistic_beta1: float | None
    logistic_beta2: float | None
    rho_o_gy: float
    t_half_o_h: float
    tau: float


def validate_non_pooled_organ_ids(organ_ids: Sequence[str]) -> None:
    """Prohibit pooling Belderbos (2005) RT-alone and Huang (2012) CRT in one front."""
    low = [oid.lower() for oid in organ_ids]
    has_belderbos = any("belderbos" in x for x in low)
    has_huang = any("huang" in x for x in low)
    if has_belderbos and has_huang:
        raise ValueError(
            "Non-pooled Branch 2A/2B guard: Belderbos (2005) and Huang (2012) cannot share a config"
        )


def _opt_f(val: str) -> float | None:
    return float(val) if val.strip() else None


@lru_cache(maxsize=8)
def _load_ntcp_registry_cached(path: Path) -> tuple[OarModelSpec, ...]:
    specs: list[OarModelSpec] = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            specs.append(
                OarModelSpec(
                    site_id=row["site_id"].strip(),
                    mode_scope=row["mode_scope"].strip(),
                    organ_id=row["organ_id"].strip(),
                    model_family=row["model_family"].strip(),
                    td50_gy=_opt_f(row["TD50_Gy"]),
                    m_val=_opt_f(row["m_val"]),
                    n_val=_opt_f(row["n_val"]),
                    logistic_intercept=_opt_f(row["logistic_intercept"]),
                    logistic_beta1=_opt_f(row["logistic_beta1"]),
                    logistic_beta2=_opt_f(row["logistic_beta2"]),
                    rho_o_gy=float(row["alpha_beta_Gy"]),
                    t_half_o_h=float(row["T_half_O_med_h"]),
                    tau=float(row["hard_feasibility_threshold_tau"]),
                )
            )
    return tuple(specs)


def load_ntcp_registry_specs(registry_csv_path: Path | None = None) -> list[OarModelSpec]:
    """Load all 16 clinical NTCP rows cleanly from manifests/clinical_ntcp_registry.csv."""
    path = registry_csv_path or (MANIFEST_DIR / "clinical_ntcp_registry.csv")
    return list(_load_ntcp_registry_cached(path.resolve()))


_VALID_TIER_B_STRATA: frozenset[str] = frozenset(
    {"High_Sparing", "Moderate_Sparing", "Low_Sparing"}
)


def _validate_dose_and_mask(d_gy: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
    d = d_gy.unsqueeze(0) if d_gy.ndim == 1 else d_gy
    if d.ndim != 2:
        raise ValueError(f"d_gy must be 1D or 2D, got shape {tuple(d_gy.shape)}")
    if not torch.is_floating_point(d):
        d = d.to(torch.float64)
    if mask is None:
        m = torch.ones(d.shape, dtype=torch.bool, device=d.device)
    else:
        m = mask.unsqueeze(0) if mask.ndim == 1 else mask
        if m.shape != d.shape:
            raise ValueError(f"mask shape {m.shape} != dose shape {d.shape}")
        m = m.to(torch.bool)
    if bool(torch.any(m & (~torch.isfinite(d)))):
        raise ValueError("Non-finite doses detected in active schedule slots")
    if bool(torch.any(m & (d < 0.0))):
        raise ValueError("Negative doses detected in active schedule slots")
    return d, m


def _broadcast_ntcp_param(
    val: Tensor | float,
    b_sz: int,
    dtype: torch.dtype,
    device: torch.device,
    name: str,
    *,
    positive: bool = False,
) -> Tensor:
    if isinstance(val, (int, float)):
        t = torch.full((b_sz,), float(val), dtype=dtype, device=device)
    else:
        raw = val.to(dtype=dtype, device=device).reshape(-1)
        if raw.numel() == 1:
            t = raw.expand(b_sz)
        elif raw.shape == (b_sz,):
            t = raw
        else:
            raise ValueError(
                f"Parameter {name} shape {tuple(val.shape)} incompatible with B={b_sz}"
            )
    if bool(torch.any(~torch.isfinite(t))):
        raise ValueError(f"Non-finite NTCP parameter {name}")
    if positive and bool(torch.any(t <= 0.0)):
        raise ValueError(f"NTCP parameter {name} must be > 0")
    return t


def eval_lkb_from_qeff_cuda(
    d_tot: Tensor,
    q_eff: Tensor,
    s_bins: Tensor,
    v_bins: Tensor,
    td50_gy: Tensor | float,
    m_val: Tensor | float,
    n_val: Tensor | float,
    rho_o_gy: Tensor | float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-owner LKB NTCP from precomputed (d_tot, q_eff): returns (ntcp, geud, eqd2_bins)."""
    with torch.inference_mode():
        b_sz = d_tot.shape[0]
        s = s_bins.to(dtype=d_tot.dtype, device=d_tot.device)
        v = v_bins.to(dtype=d_tot.dtype, device=d_tot.device)
        if s.ndim == 1:
            s, v = s.unsqueeze(0), v.unsqueeze(0)
        td50_b = _broadcast_ntcp_param(
            td50_gy, b_sz, d_tot.dtype, d_tot.device, "td50_gy", positive=True
        )
        m_b = _broadcast_ntcp_param(m_val, b_sz, d_tot.dtype, d_tot.device, "m_val", positive=True)
        n_b = _broadcast_ntcp_param(n_val, b_sz, d_tot.dtype, d_tot.device, "n_val", positive=True)
        rho_b = _broadcast_ntcp_param(
            rho_o_gy, b_sz, d_tot.dtype, d_tot.device, "rho_o_gy", positive=True
        )
        while td50_b.ndim < s.ndim - 1:
            td50_b, m_b = td50_b.unsqueeze(-1), m_b.unsqueeze(-1)
            n_b, rho_b = n_b.unsqueeze(-1), rho_b.unsqueeze(-1)

        bed_bins = s * d_tot + (s**2) * q_eff.unsqueeze(-1) / rho_b.unsqueeze(-1)
        eqd2_bins = bed_bins / (1.0 + 2.0 / rho_b.unsqueeze(-1))
        x_pos = torch.clamp(eqd2_bins, min=0.0)
        x_max = x_pos.amax(dim=-1, keepdim=True)
        ratio = torch.where(x_max > 0.0, x_pos / torch.clamp(x_max, min=1e-30), 0.0)
        geud = x_max.squeeze(-1) * torch.pow(
            torch.sum(v * torch.pow(ratio, (1.0 / n_b).unsqueeze(-1)), dim=-1), n_b
        )
        z = (geud - td50_b) / (m_b * td50_b)
        ntcp = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        return ntcp, geud, eqd2_bins


def eval_lkb_ntcp_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    s_bins: Tensor,
    v_bins: Tensor,
    td50_gy: Tensor | float,
    m_val: Tensor | float,
    n_val: Tensor | float,
    rho_o_gy: Tensor | float,
    t_half_o_h: Tensor | float,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Exact nonlinear LKB NTCP order: per-bin BED_Ok -> EQD2_Ok -> gEUD_O -> Phi."""
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        rep = markov_lea_catcheside_cuda(d, t, dr, t_half_o_h, m, _validated=True)
        d_tot = torch.sum(torch.where(m, d, torch.zeros_like(d)), dim=1, keepdim=True)
        ntcp, geud, _ = eval_lkb_from_qeff_cuda(
            d_tot, rep.q_eff_total, s_bins, v_bins, td50_gy, m_val, n_val, rho_o_gy
        )
        return ntcp, geud


def eval_christianen_logistic_cuda(
    d_gy: Tensor,
    s_spcm: Tensor,
    v_spcm: Tensor,
    s_sgl: Tensor,
    v_sgl: Tensor,
    mask: Tensor | None = None,
    *,
    eqd2_mode: bool = False,
    t_start_h: Tensor | None = None,
    dose_rate_gy_h: Tensor | None = None,
    t_half_o_h: Tensor | float = 2.0,
    intercept: Tensor | float = -6.09,
    beta_spcm: Tensor | float = 0.057,
    beta_sgl: Tensor | float = 0.037,
) -> Tensor:
    """Christianen (2012) dysphagia logistic NTCP (raw physical Gy primary & optional EQD2)."""
    with torch.inference_mode():
        if eqd2_mode:
            if t_start_h is None or dose_rate_gy_h is None:
                raise ValueError("eqd2_mode=True requires t_start_h and dose_rate_gy_h")
            d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
            rep = markov_lea_catcheside_cuda(d, t, dr, t_half_o_h, m, _validated=True)
        else:
            d, m = _validate_dose_and_mask(d_gy, mask)
            rep = None

        b_sz = d.shape[0]
        b0 = _broadcast_ntcp_param(intercept, b_sz, d.dtype, d.device, "intercept")
        b1 = _broadcast_ntcp_param(beta_spcm, b_sz, d.dtype, d.device, "beta_spcm")
        b2 = _broadcast_ntcp_param(beta_sgl, b_sz, d.dtype, d.device, "beta_sgl")
        s1 = s_spcm.to(dtype=d.dtype, device=d.device)
        v1 = v_spcm.to(dtype=d.dtype, device=d.device)
        s2 = s_sgl.to(dtype=d.dtype, device=d.device)
        v2 = v_sgl.to(dtype=d.dtype, device=d.device)

        if rep is not None:
            d_tot = torch.sum(torch.where(m, d, 0.0), dim=1, keepdim=True)
            eqd2_1 = (s1 * d_tot + scale_q_eff_bins(s1, rep.q_eff_total) / 3.0) / (1.0 + 2.0 / 3.0)
            eqd2_2 = (s2 * d_tot + scale_q_eff_bins(s2, rep.q_eff_total) / 3.0) / (1.0 + 2.0 / 3.0)
            mean_spcm = torch.sum(v1 * eqd2_1, dim=-1)
            mean_sgl = torch.sum(v2 * eqd2_2, dim=-1)
        else:
            d_tot_1d = torch.sum(torch.where(m, d, torch.zeros_like(d)), dim=1)
            mean_spcm = torch.sum(v1 * s1, dim=-1) * d_tot_1d
            mean_sgl = torch.sum(v2 * s2, dim=-1) * d_tot_1d

        logit = b0 + b1 * mean_spcm + b2 * mean_sgl
        return torch.sigmoid(logit)


def eval_huang_logistic_cuda(
    d_gy: Tensor,
    s_bins: Tensor,
    v_bins: Tensor,
    mask: Tensor | None = None,
    *,
    con_chemo: Tensor | float = 1.0,
    intercept: Tensor | float = -3.13,
    beta_med: Tensor | float = 0.0688,
    beta_chemo: Tensor | float = 1.50,
) -> Tensor:
    """Huang et al. (2012) physical mean-dose CRT esophagitis model (fraction-size invariant)."""
    with torch.inference_mode():
        d, m = _validate_dose_and_mask(d_gy, mask)
        b_sz = d.shape[0]
        cc = _broadcast_ntcp_param(con_chemo, b_sz, d.dtype, d.device, "con_chemo")
        b0 = _broadcast_ntcp_param(intercept, b_sz, d.dtype, d.device, "intercept")
        bm = _broadcast_ntcp_param(beta_med, b_sz, d.dtype, d.device, "beta_med")
        bc = _broadcast_ntcp_param(beta_chemo, b_sz, d.dtype, d.device, "beta_chemo")
        s = s_bins.to(dtype=d.dtype, device=d.device)
        v = v_bins.to(dtype=d.dtype, device=d.device)
        d_tot = torch.sum(torch.where(m, d, torch.zeros_like(d)), dim=1)
        med_gy = torch.sum(v * s, dim=-1) * d_tot
        logit = b0 + bm * med_gy + bc * cc
        return torch.sigmoid(logit)


def eval_p_plus_indep_cuda(tcp_eot: Tensor, ntcp_by_organ: Mapping[str, Tensor]) -> Tensor:
    """Compute non-pooled uncomplicated tumour control P+_indep = TCP * prod(1 - NTCP_O)."""
    validate_non_pooled_organ_ids(list(ntcp_by_organ.keys()))
    with torch.inference_mode():
        surv_oars = torch.ones_like(tcp_eot)
        for ntcp in ntcp_by_organ.values():
            surv_oars = surv_oars * (1.0 - ntcp)
        return tcp_eot * surv_oars


def check_w95_5_attainability_cuda(
    zero_dose_ntcp_by_organ: Mapping[str, Tensor],
    tau_target: float = 0.05,
) -> tuple[bool, str, float]:
    """Screen zero-dose NTCP_max > tau_target for W_95/5 non-attainability."""
    validate_non_pooled_organ_ids(list(zero_dose_ntcp_by_organ.keys()))
    if not zero_dose_ntcp_by_organ:
        raise ValueError("zero_dose_ntcp_by_organ cannot be empty")
    max_zero = max(float(v.max().item()) for v in zero_dose_ntcp_by_organ.values())
    if max_zero > tau_target:
        msg = f"UNATTAINABLE_BASELINE_GT_5PCT (zero-dose NTCP_max={max_zero * 100.0:.2f}% > 5%)"
        return False, msg, max_zero
    return True, "ATTAINABLE", max_zero


@lru_cache(maxsize=4)
def _load_tier_b_raw(path: Path) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["archetypes"]
    return raw


def load_tier_b_dvhs(
    stratum: str = "Moderate_Sparing",
    tier_b_json_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load frozen Tier B synthetic 20-bin DVHs read-only for High/Moderate/Low_Sparing."""
    if stratum not in _VALID_TIER_B_STRATA:
        valid = sorted(_VALID_TIER_B_STRATA)
        raise ValueError(f"Unsupported Tier B stratum {stratum!r}; expected one of {valid}")
    path = (tier_b_json_path or (MANIFEST_DIR / "tier_b_synthetic_dvhs.json")).resolve()
    raw = _load_tier_b_raw(path)
    return {
        key: {
            "s_Ok": list(val[stratum]["s_Ok"]),
            "v_Ok": list(val[stratum]["v_Ok"]),
        }
        for key, val in raw.items()
    }


def load_tier_b_moderate_dvhs(tier_b_json_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load frozen Tier B synthetic Moderate_Sparing 20-bin DVHs read-only."""
    return load_tier_b_dvhs("Moderate_Sparing", tier_b_json_path)
