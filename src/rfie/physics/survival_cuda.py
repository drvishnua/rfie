"""Vectorized survival kernels (LQ, LQL, USC C0/C1, IndRep) in PyTorch CUDA/CPU."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from rfie.physics.repair_cuda import (
    g_safe_torch,
    markov_lea_catcheside_cuda,
    validate_schedule_tensors,
)


@dataclass(frozen=True)
class SurvivalResult:
    """Survival log-kill output with explicit G_eff approximation provenance flag."""

    kernel_name: str
    neg_ln_sf_per_fx: Tensor  # [B, n]
    cumulative_neg_ln_sf: Tensor  # [B]
    sf_per_fx: Tensor  # [B, n]
    g_eff_per_fx: Tensor  # [B, n]
    uses_geff_approximation: bool


def _broadcast_param(
    val: Tensor | float, ref: Tensor, name: str, *, positive: bool = False
) -> Tensor:
    b_sz = ref.shape[0]
    if isinstance(val, (int, float)):
        t = torch.full((b_sz, 1), float(val), dtype=ref.dtype, device=ref.device)
    else:
        raw = val.to(dtype=ref.dtype, device=ref.device).reshape(-1)
        if raw.numel() == 1:
            t = raw.expand(b_sz).reshape(b_sz, 1)
        elif raw.shape == (b_sz,):
            t = raw.reshape(b_sz, 1)
        else:
            raise ValueError(
                f"Parameter {name} shape {tuple(val.shape)} incompatible with B={b_sz}"
            )
    if bool(torch.any(~torch.isfinite(t))):
        raise ValueError(f"Non-finite parameter {name}")
    if positive and bool(torch.any(t <= 0.0)):
        raise ValueError(f"Parameter {name} must be > 0")
    return t


def _compute_geff(d: Tensor, q_eff: Tensor, m: Tensor) -> Tensor:
    active = m & (d > 0.0)
    d2_safe = torch.where(active, d**2, torch.ones_like(d))
    return torch.where(active, q_eff / d2_safe, torch.ones_like(d))


def eval_survival_lq_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    alpha_gy_inv: Tensor | float,
    beta_gy_inv2: Tensor | float,
    t_half_h: Tensor | float,
    mask: Tensor | None = None,
) -> SurvivalResult:
    """Exact O(n) Markovian Linear-Quadratic survival (uses_geff_approximation=False)."""
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        rep = markov_lea_catcheside_cuda(d, t, dr, t_half_h, m, _validated=True)
        a = _broadcast_param(alpha_gy_inv, d, "alpha_gy_inv")
        b = _broadcast_param(beta_gy_inv2, d, "beta_gy_inv2")
        neg_ln_sf = torch.where(m & (d > 0.0), a * d + b * rep.q_eff_per_fx, torch.zeros_like(d))
        g_eff = _compute_geff(d, rep.q_eff_per_fx, m)
        return SurvivalResult(
            kernel_name="LQ_exact",
            neg_ln_sf_per_fx=neg_ln_sf,
            cumulative_neg_ln_sf=torch.sum(neg_ln_sf, dim=1),
            sf_per_fx=torch.exp(-neg_ln_sf),
            g_eff_per_fx=g_eff,
            uses_geff_approximation=False,
        )


def eval_survival_lql_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    alpha_gy_inv: Tensor | float,
    beta_gy_inv2: Tensor | float,
    t_half_h: Tensor | float,
    delta_lql: Tensor | float = 0.1,
    mask: Tensor | None = None,
) -> SurvivalResult:
    """Guerrero-Li LQL kernel with approximate G_eff,i repair scaling."""
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        rep = markov_lea_catcheside_cuda(d, t, dr, t_half_h, m, _validated=True)
        a = _broadcast_param(alpha_gy_inv, d, "alpha_gy_inv")
        b = _broadcast_param(beta_gy_inv2, d, "beta_gy_inv2")
        delta = _broadcast_param(delta_lql, d, "delta_lql")
        if bool(torch.any(delta < 0.0)):
            raise ValueError("delta_lql must be >= 0")
        g_eff = _compute_geff(d, rep.q_eff_per_fx, m)
        lql_scale = g_safe_torch(delta * d)
        neg_ln_sf = torch.where(
            m & (d > 0.0),
            a * d + b * rep.q_eff_per_fx * lql_scale,
            torch.zeros_like(d),
        )
        return SurvivalResult(
            kernel_name="Guerrero_Li_LQL",
            neg_ln_sf_per_fx=neg_ln_sf,
            cumulative_neg_ln_sf=torch.sum(neg_ln_sf, dim=1),
            sf_per_fx=torch.exp(-neg_ln_sf),
            g_eff_per_fx=g_eff,
            uses_geff_approximation=True,
        )


def eval_survival_usc_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    alpha_gy_inv: Tensor | float,
    beta_gy_inv2: Tensor | float,
    t_half_h: Tensor | float,
    d_t_gy: Tensor | float = 6.2,
    *,
    mode: str = "C1",
    d0_gy: Tensor | float | None = None,
    mask: Tensor | None = None,
) -> SurvivalResult:
    """Park Universal Survival Curve (C0 and C1 branches) with approximate G_eff,i."""
    if mode not in {"C0", "C1"}:
        raise ValueError(f"Unsupported USC mode {mode!r}; expected 'C0' or 'C1'")
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        rep = markov_lea_catcheside_cuda(d, t, dr, t_half_h, m, _validated=True)
        a = _broadcast_param(alpha_gy_inv, d, "alpha_gy_inv")
        b = _broadcast_param(beta_gy_inv2, d, "beta_gy_inv2")
        dt = _broadcast_param(d_t_gy, d, "d_t_gy", positive=True)
        g_eff = _compute_geff(d, rep.q_eff_per_fx, m)

        lq_kill = a * d + b * rep.q_eff_per_fx
        kill_at_dt = a * dt + b * g_eff * (dt**2)
        if mode == "C1":
            inv_d0 = a + 2.0 * b * g_eff * dt
        elif d0_gy is not None:
            inv_d0 = 1.0 / _broadcast_param(d0_gy, d, "d0_gy", positive=True)
        else:
            # Default C0 slope (value-continuous at d_T with distinct derivative kink).
            inv_d0 = a + b * g_eff * dt
        high_kill = kill_at_dt + inv_d0 * (d - dt)
        neg_ln_sf = torch.where(
            m & (d > 0.0),
            torch.where(d > dt, high_kill, lq_kill),
            torch.zeros_like(d),
        )
        return SurvivalResult(
            kernel_name=f"Park_USC_{mode}",
            neg_ln_sf_per_fx=neg_ln_sf,
            cumulative_neg_ln_sf=torch.sum(neg_ln_sf, dim=1),
            sf_per_fx=torch.exp(-neg_ln_sf),
            g_eff_per_fx=g_eff,
            uses_geff_approximation=True,
        )


def eval_survival_indrep_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    alpha_r_gy_inv: Tensor | float,
    alpha_s_gy_inv: Tensor | float,
    d_c_gy: Tensor | float,
    beta_gy_inv2: Tensor | float,
    t_half_h: Tensor | float,
    mask: Tensor | None = None,
) -> SurvivalResult:
    """Conditional Joiner IndRep survival kernel with approximate G_eff,i flag."""
    with torch.inference_mode():
        d, t, dr, m, _ = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        rep = markov_lea_catcheside_cuda(d, t, dr, t_half_h, m, _validated=True)
        ar = _broadcast_param(alpha_r_gy_inv, d, "alpha_r_gy_inv", positive=True)
        as_val = _broadcast_param(alpha_s_gy_inv, d, "alpha_s_gy_inv", positive=True)
        dc = _broadcast_param(d_c_gy, d, "d_c_gy", positive=True)
        b = _broadcast_param(beta_gy_inv2, d, "beta_gy_inv2")
        g_eff = _compute_geff(d, rep.q_eff_per_fx, m)
        alpha_eff = ar * (1.0 + (as_val / ar - 1.0) * torch.exp(-d / dc))
        neg_ln_sf = torch.where(
            m & (d > 0.0),
            alpha_eff * d + b * rep.q_eff_per_fx,
            torch.zeros_like(d),
        )
        return SurvivalResult(
            kernel_name="Joiner_IndRep",
            neg_ln_sf_per_fx=neg_ln_sf,
            cumulative_neg_ln_sf=torch.sum(neg_ln_sf, dim=1),
            sf_per_fx=torch.exp(-neg_ln_sf),
            g_eff_per_fx=g_eff,
            uses_geff_approximation=True,
        )
