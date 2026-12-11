"""Vectorized O(n) Markovian Lea-Catcheside repair kernel in PyTorch CUDA/CPU."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RepairKernelResult:
    """Outputs from O(n) Markovian Lea-Catcheside repair kernel."""

    q_eff_per_fx: Tensor  # [B, n] Gy^2
    q_eff_total: Tensor  # [B] Gy^2
    tau_h: Tensor  # [B, n] hours


def _as_2d_float(tensor: Tensor, name: str) -> Tensor:
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(tensor.shape)}")
    if not torch.is_floating_point(tensor):
        tensor = tensor.to(torch.float64)
    return tensor


def _standardize_schedule_tensors(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Reshape schedule tensors to [B, n] floating views and compute tau without syncs."""
    d = _as_2d_float(d_gy, "d_gy")
    t = _as_2d_float(t_start_h, "t_start_h")
    dr = _as_2d_float(dose_rate_gy_h, "dose_rate_gy_h")
    if d.shape != t.shape or d.shape != dr.shape:
        raise ValueError(f"Shape mismatch: d={d.shape}, t={t.shape}, dr={dr.shape}")
    if mask is None:
        m = torch.ones(d.shape, dtype=torch.bool, device=d.device)
    else:
        m = mask.unsqueeze(0) if mask.ndim == 1 else mask
        if m.shape != d.shape:
            raise ValueError(f"mask shape {m.shape} != schedule shape {d.shape}")
        m = m.to(torch.bool)
    dr_safe = torch.where(m & (dr > 0.0), dr, torch.ones_like(dr))
    tau = torch.where(m & (d > 0.0), d / dr_safe, torch.zeros_like(d))
    return d, t, dr_safe, m, tau


def validate_schedule_tensors(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Validate schedule tensors (Gy, hours, Gy/h) with vectorized zero-loop checks."""
    d, t, dr_safe, m, tau = _standardize_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)

    if bool(torch.any(m & (~torch.isfinite(d) | ~torch.isfinite(t) | ~torch.isfinite(dr_safe)))):
        raise ValueError("Non-finite values detected in active schedule slots")
    if bool(torch.any(m & ((d < 0.0) | (t < 0.0)))):
        raise ValueError("Negative doses or start times detected in active slots")
    dr_2d = _as_2d_float(dose_rate_gy_h, "dose_rate_gy_h")
    if bool(torch.any(m & ((~torch.isfinite(dr_2d)) | (dr_2d <= 0.0)))):
        raise ValueError("Non-positive or non-finite dose rates detected (must be > 0 Gy/h)")

    if d.shape[1] > 1:
        neg_inf = torch.full_like(t, float("-inf"))
        t_masked = torch.where(m, t, neg_inf)
        prev_max_t, _ = torch.cummax(t_masked[:, :-1], dim=1)
        if bool(torch.any(m[:, 1:] & (t[:, 1:] < prev_max_t))):
            raise ValueError("Non-monotonic fraction start times detected across active slots")

        end_masked = torch.where(m & (d > 0.0), t + tau, t_masked)
        prev_max_end, _ = torch.cummax(end_masked[:, :-1], dim=1)
        if bool(torch.any(m[:, 1:] & (t[:, 1:] < prev_max_end - 1e-11))):
            raise ValueError("Overlapping beam-on intervals detected across active slots")
    return d, t, dr_safe, m, tau


def _small_x_thresh(x: Tensor) -> float:
    return 0.08 if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else 1e-3


def phi_safe_torch(x: Tensor) -> Tensor:
    """Zero-warning, NaN-free Taylor-guarded phi(x) = (1 - exp(-x)) / x."""
    small = torch.abs(x) < _small_x_thresh(x)
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = (
        1.0
        - x / 2.0
        + (x**2) / 6.0
        - (x**3) / 24.0
        + (x**4) / 120.0
        - (x**5) / 720.0
    )
    exact = -torch.expm1(-x_safe) / x_safe
    return torch.where(small, taylor, exact)


def _g_taylor_thresh(x: Tensor) -> float:
    return 0.08 if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else 0.05


def g_safe_torch(x: Tensor) -> Tensor:
    """Zero-warning, NaN-free Taylor-guarded Lea-Catcheside g(x) = 2*(x - 1 + exp(-x)) / x^2."""
    small = torch.abs(x) < _g_taylor_thresh(x)
    x_safe = torch.where(small, torch.ones_like(x), x)
    taylor = (
        1.0
        - x / 3.0
        + (x**2) / 12.0
        - (x**3) / 60.0
        + (x**4) / 360.0
        - (x**5) / 2520.0
        + (x**6) / 20160.0
        - (x**7) / 181440.0
    )
    exact = 2.0 * (x_safe + torch.expm1(-x_safe)) / (x_safe**2)
    return torch.where(small, taylor, exact)


def markov_lea_catcheside_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    t_half_h: Tensor | float,
    mask: Tensor | None = None,
    *,
    _validated: bool = False,
) -> RepairKernelResult:
    """Vectorized O(n) Markovian Lea-Catcheside repair kernel across [B, n] schedules."""
    with torch.inference_mode():
        d, t, _dr, m, tau = (
            _standardize_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
            if _validated
            else validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        )
        b_sz, n_fx = d.shape
        if isinstance(t_half_h, (int, float)):
            th = torch.full((b_sz,), float(t_half_h), dtype=d.dtype, device=d.device)
        else:
            th_raw = t_half_h.to(dtype=d.dtype, device=d.device).reshape(-1)
            if th_raw.numel() == 1:
                th = th_raw.expand(b_sz)
            elif th_raw.shape == (b_sz,):
                th = th_raw
            else:
                raise ValueError(
                    f"t_half_h shape {tuple(t_half_h.shape)} incompatible with B={b_sz}"
                )
        if bool(torch.any((~torch.isfinite(th)) | (th <= 0.0))):
            raise ValueError("Repair half-time t_half_h must be finite and > 0 hours")

        mu = math.log(2.0) / th
        m_prev = torch.zeros((b_sz,), dtype=d.dtype, device=d.device)
        t_prev_end = torch.zeros((b_sz,), dtype=d.dtype, device=d.device)
        has_active = torch.zeros((b_sz,), dtype=torch.bool, device=d.device)
        q_eff_cols: list[Tensor] = []

        for i in range(n_fx):
            di = d[:, i]
            ti = t[:, i]
            tau_i = tau[:, i]
            active_i = m[:, i] & (di > 0.0)

            raw_gap = torch.where(has_active, torch.clamp(ti - t_prev_end, min=0.0), 0.0)
            m_minus = m_prev * torch.exp(-mu * raw_gap)
            x_i = torch.where(active_i, mu * tau_i, torch.zeros_like(di))
            phi_i = phi_safe_torch(x_i)
            g_i = g_safe_torch(x_i)

            qi = torch.where(
                active_i,
                g_i * (di**2) + 2.0 * di * phi_i * m_minus,
                torch.zeros_like(di),
            )
            q_eff_cols.append(qi)

            m_new = m_minus * torch.exp(-x_i) + di * phi_i
            m_prev = torch.where(active_i, m_new, m_prev)
            t_prev_end = torch.where(active_i, ti + tau_i, t_prev_end)
            has_active = has_active | active_i

        q_eff = torch.stack(q_eff_cols, dim=1) if q_eff_cols else torch.zeros_like(d)
        return RepairKernelResult(
            q_eff_per_fx=q_eff,
            q_eff_total=torch.sum(q_eff, dim=1),
            tau_h=tau,
        )


def scale_q_eff_bins(s_bins: Tensor, q_tilde_o_eff: Tensor) -> Tensor:
    """Proportional DVH scaling identity: Q_eff,Ok = s_Ok^2 * Q_tilde_O_eff -> [B, K]."""
    s = s_bins.unsqueeze(0) if s_bins.ndim == 1 else s_bins
    q = q_tilde_o_eff.unsqueeze(-1) if q_tilde_o_eff.ndim == 1 else q_tilde_o_eff
    return (s**2) * q
