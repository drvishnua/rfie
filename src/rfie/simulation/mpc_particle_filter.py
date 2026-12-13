"""Dual-observation Student-t (df=4) + 10% MCAR likelihood & Liu-West (2001) filter."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from rfie.physics.ntcp_cuda import (
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
    load_tier_b_dvhs,
)
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.search.arm0_and_lens2 import OpenKbpHnsccCohort
from rfie.simulation.mpc_virtual_patients import PairedVirtualCohort

_Q16_Z: tuple[float, ...] = tuple(
    float(x) for x in stats.norm.ppf((np.arange(16, dtype=np.float64) + 0.5) / 16.0)
)

_PARAM_KEYS: tuple[str, ...] = (
    "alpha_s", "rho_t_gy", "t_k_h", "t_eff_h", "t_half_t_h",
    "kappa_r", "oer_alpha", "oer_beta", "f_s0", "f_r0", "f_h0", "n0_default",
)
_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "alpha_s": (0.08, 0.65), "rho_t_gy": (1.0, 15.0), "t_k_h": (168.0, 1344.0),
    "t_eff_h": (48.0, 720.0), "t_half_t_h": (0.25, 3.0), "kappa_r": (0.50, 0.85),
    "oer_alpha": (2.0, 3.0), "oer_beta": (2.2, 3.2),
    "f_s0": (0.02, 0.96), "f_r0": (0.02, 0.96), "f_h0": (0.02, 0.96),
    "n0_default": (1e6, 1e9),
}


def student_t_dual_loglik(
    v_pf: np.ndarray,
    h_pf: np.ndarray,
    v_obs: np.ndarray,
    h_obs: np.ndarray,
    mask_v: np.ndarray,
    mask_h: np.ndarray,
    *,
    df: float = 4.0,
    sigma_v: float = 0.12,
    sigma_h: float = 0.35,
) -> np.ndarray:
    """Student-t (nu=4) log-likelihood over non-missing (log V, logit H) channels [V, N_p]."""
    lv_pf = np.log(np.maximum(v_pf, 1e-12))
    lv_obs = np.log(np.maximum(v_obs[:, None], 1e-12))
    hc_pf = np.clip(h_pf, 1e-4, 1.0 - 1e-4)
    hc_obs = np.clip(h_obs[:, None], 1e-4, 1.0 - 1e-4)
    lh_pf = np.log(hc_pf / (1.0 - hc_pf))
    lh_obs = np.log(hc_obs / (1.0 - hc_obs))

    ll_v = -0.5 * (df + 1.0) * np.log1p(((lv_obs - lv_pf) ** 2) / (df * (sigma_v ** 2)))
    ll_h = -0.5 * (df + 1.0) * np.log1p(((lh_obs - lh_pf) ** 2) / (df * (sigma_h ** 2)))
    mv = mask_v[:, None].astype(np.float64)
    mh = mask_h[:, None].astype(np.float64)
    return np.asarray(mv * ll_v + mh * ll_h, dtype=np.float64)


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized systematic resampling over [V_sub, N_p] particle weights."""
    v, n_p = w.shape
    cdf = np.cumsum(w, axis=1)
    cdf[:, -1] = 1.0
    u0 = rng.random((v, 1)) / n_p
    u = u0 + np.arange(n_p, dtype=np.float64)[None, :] / n_p
    idx = np.zeros((v, n_p), dtype=np.int64)
    for i in range(v):
        idx[i] = np.searchsorted(cdf[i], u[i], side="right").clip(0, n_p - 1)
    return idx


def liu_west_rejuvenate(
    pf_t: dict[str, Tensor],
    w_pf: np.ndarray,
    r_idx: np.ndarray,
    rows: np.ndarray,
    rng: np.random.Generator,
    *,
    delta: float = 0.98,
) -> None:
    """Resample rows and apply Liu-West (2001) kernel shrinkage in-place on pf_t."""
    v_tot = int(w_pf.shape[0])
    n_p = int(w_pf.shape[1])
    v_sub = int(rows.shape[0])
    if v_sub == 0:
        return
    a = (3.0 * delta - 1.0) / (2.0 * delta)
    h_scale = math.sqrt(max(1.0 - a * a, 1e-8))
    dev = next(iter(pf_t.values())).device

    # Gather pre-resample cloud [V_sub, N_p, D] for weighted mean/cov, using log(n0) for scale.
    d_dim = len(_PARAM_KEYS)
    pre = np.stack([
        (
            torch.log(pf_t[k].view(v_tot, n_p)[rows]) if k == "n0_default"
            else pf_t[k].view(v_tot, n_p)[rows]
        ).cpu().numpy()
        for k in _PARAM_KEYS
    ], axis=-1)
    w_sub = w_pf[rows]  # [V_sub, N_p]
    w_mean = np.sum(w_sub[:, :, None] * pre, axis=1, keepdims=True)  # [V_sub, 1, D]
    diff = pre - w_mean
    res_p = np.take_along_axis(pre, r_idx[:, :, None], axis=1)
    z_noise = rng.standard_normal((v_sub, n_p, d_dim))

    post = np.empty_like(res_p)
    eye_d = 1e-9 * np.eye(d_dim, dtype=np.float64)
    for i in range(v_sub):
        cov_i = (diff[i].T * w_sub[i][None, :]) @ diff[i] + eye_d
        cov_i = 0.5 * (cov_i + cov_i.T)
        chol = np.linalg.cholesky(cov_i)
        post[i] = a * res_p[i] + (1.0 - a) * w_mean[i] + h_scale * (z_noise[i] @ chol.T)

    for j, k in enumerate(_PARAM_KEYS):
        lo, hi = _PARAM_BOUNDS[k]
        vals = np.exp(post[:, :, j]) if k == "n0_default" else post[:, :, j]
        vals = np.clip(vals, lo, hi)
        arr2 = pf_t[k].view(v_tot, n_p)
        arr2[rows] = torch.tensor(vals, dtype=torch.float64, device=dev)

    # Renormalize hypoxic/normoxic compartment fractions to sum to 1.0.
    fs = pf_t["f_s0"].view(v_tot, n_p)
    fr = pf_t["f_r0"].view(v_tot, n_p)
    fh = pf_t["f_h0"].view(v_tot, n_p)
    f_sum = torch.clamp(fs[rows] + fr[rows] + fh[rows], min=1e-12)
    fs[rows] /= f_sum
    fr[rows] /= f_sum
    fh[rows] /= f_sum


def eval_oars_vp(
    vp: PairedVirtualCohort,
    d_t: Tensor,
    t_t: Tensor,
    dr_t: Tensor,
    m_t: Tensor,
    case_idx_t: Tensor,
    cohort: OpenKbpHnsccCohort | None,
    dev: torch.device,
    *,
    pop_override: dict[str, dict[str, Any]] | None = None,
    apply_inner_re: bool = True,
    guard_mode: bool = False,
) -> Tensor:
    """Evaluate [B, K_oars] NTCPs (with Q=16 Level-2 predictive integration in guard_mode)."""
    b_sz = int(d_t.shape[0])
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1, keepdim=True)
    q_cache: dict[float, Tensor] = {}
    tb_cache = None if vp.config_id == "1A_HNSCC_Pure" else {
        st: load_tier_b_dvhs(st) for st in ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
    }
    st_names = ("High_Sparing", "Moderate_Sparing", "Low_Sparing")
    out_cols: list[Tensor] = []

    for sp in vp.organ_specs:
        nm, oid = sp["name"], sp["organ_id"]
        pop = pop_override[nm] if pop_override else None
        th_val = float(pop["T_half_O_pop"]) if (pop and "T_half_O_pop" in pop) else float(sp["t_half_med_h"])  # noqa: E501
        if th_val not in q_cache:
            q_cache[th_val] = markov_lea_catcheside_cuda(
                d_t, t_t, dr_t, th_val, mask=m_t, _validated=True
            ).q_eff_total
        q_v = q_cache[th_val]

        if vp.config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid") and oid != "swallowing_spcm_sgl":
            assert cohort is not None
            s_o = cohort.s_by_oar[oid].to(dev)[case_idx_t]
            v_o = cohort.v_by_oar[oid].to(dev)[case_idx_t]
        elif oid != "swallowing_spcm_sgl":
            assert tb_cache is not None
            tb_k = str(sp["tb_key"])
            s_o = torch.stack([
                torch.tensor(tb_cache[st_names[int(c)]][tb_k]["s_Ok"], dtype=torch.float64, device=dev)  # noqa: E501
                for c in case_idx_t.cpu().tolist()
            ], dim=0)
            v_o = torch.stack([
                torch.tensor(tb_cache[st_names[int(c)]][tb_k]["v_Ok"], dtype=torch.float64, device=dev)  # noqa: E501
                for c in case_idx_t.cpu().tolist()
            ], dim=0)
        else:
            assert tb_cache is not None
            tb_m = tb_cache["Moderate_Sparing"]
            dys = eval_christianen_logistic_cuda(
                d_t,
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                torch.tensor(tb_m["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64, device=dev),  # noqa: E501
                m_t, eqd2_mode=False,
            )
            if apply_inner_re:
                l_re = torch.tensor(vp.inner_re[nm]["logit_re"], dtype=torch.float64, device=dev)
                dys = torch.sigmoid(torch.logit(torch.clamp(dys, 1e-9, 1.0 - 1e-9)) + l_re)
            elif guard_mode:
                base_l = torch.logit(torch.clamp(dys, 1e-9, 1.0 - 1e-9))
                dys = sum(torch.sigmoid(base_l + 0.40 * z) for z in _Q16_Z) / 16.0  # type: ignore[assignment]
            out_cols.append(dys)
            continue

        if sp["model_family"] == "LKB":
            td50 = float(pop["TD50_pop"]) if pop else float(sp["TD50"])
            m_v = float(pop["m_pop"]) if pop else float(sp["m"])
            n_v = float(pop["n_pop"]) if pop else float(sp["n"])
            if apply_inner_re:
                td_t = torch.tensor(td50 * vp.inner_re[nm]["td50_mult"], dtype=torch.float64, device=dev)  # noqa: E501
                nt, _, _ = eval_lkb_from_qeff_cuda(d_tot, q_v, s_o, v_o, td_t, m_v, n_v, float(sp["rho_O"]))  # noqa: E501
            elif guard_mode:
                nt_acc = torch.zeros(b_sz, dtype=torch.float64, device=dev)
                for z in _Q16_Z:
                    td_q = torch.full((b_sz,), td50 * math.exp(-0.08 * z), dtype=torch.float64, device=dev)  # noqa: E501
                    nt_q, _, _ = eval_lkb_from_qeff_cuda(d_tot, q_v, s_o, v_o, td_q, m_v, n_v, float(sp["rho_O"]))  # noqa: E501
                    nt_acc += nt_q
                nt = nt_acc / 16.0
            else:
                td_t = torch.full((b_sz,), td50, dtype=torch.float64, device=dev)
                nt, _, _ = eval_lkb_from_qeff_cuda(d_tot, q_v, s_o, v_o, td_t, m_v, n_v, float(sp["rho_O"]))  # noqa: E501
        else:
            nt = eval_huang_logistic_cuda(d_t, s_o, v_o, mask=m_t)
            if apply_inner_re:
                l_re = torch.tensor(vp.inner_re[nm]["logit_re"], dtype=torch.float64, device=dev)
                nt = torch.sigmoid(torch.logit(torch.clamp(nt, 1e-9, 1.0 - 1e-9)) + l_re)
            elif guard_mode:
                base_l = torch.logit(torch.clamp(nt, 1e-9, 1.0 - 1e-9))
                nt = sum(torch.sigmoid(base_l + 0.40 * z) for z in _Q16_Z) / 16.0  # type: ignore[assignment]
        out_cols.append(nt)
    return torch.stack(out_cols, dim=1)
