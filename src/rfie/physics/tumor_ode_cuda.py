"""Vectorized Hybrid Impulse-ODE tumour kinetics across [B, n] schedules (PyTorch CUDA/CPU)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from rfie.config import MANIFEST_DIR
from rfie.physics.repair_cuda import g_safe_torch, phi_safe_torch, validate_schedule_tensors


@dataclass(frozen=True)
class SiteKineticsParams:
    """Frozen tumour kinetic parameters for one cancer site from tumor_kinetics_priors.csv."""

    site_id: str
    v0_cc: float
    rho_clon_per_cc: float
    n0_default: float
    alpha_s: float
    rho_t_gy: float
    t_k_h: float
    t_eff_h: float
    k_cap_mult: float
    eta_d: float
    f_s0: float
    f_r0: float
    f_h0: float
    kappa_r: float
    oer_alpha: float
    oer_beta: float
    t_half_t_h: float
    psi_r: float
    rho_r: float
    t_reox_h: float
    gamma_shrink: float
    t_clear_h: float
    phi_stroma: float


@dataclass(frozen=True)
class TumorOdeResult:
    """Outputs and exact conservation diagnostics from vectorized Hybrid Impulse-ODE."""

    n_s: Tensor
    n_r: Tensor
    n_h: Tensor
    n_d: Tensor
    n_surv: Tensor
    tcp_eot: Tensor
    m_t: Tensor
    max_mass_conservation_err: float
    max_vol_jump: float


def load_site_kinetics_dict(
    priors_csv_path: Path | None = None,
) -> dict[str, SiteKineticsParams]:
    """Load nominal site-specific and shared tumour kinetic anchors read-only."""
    path = priors_csv_path or (MANIFEST_DIR / "tumor_kinetics_priors.csv")
    raw: dict[str, float] = {}
    simplex: tuple[float, float, float] = (0.65, 0.15, 0.20)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            val = row["nominal_anchor_value"]
            if "/" in val:
                parts = [float(x) for x in val.split("/")]
                simplex = (parts[0], parts[1], parts[2])
            else:
                raw[row["param_id"]] = float(val)

    out: dict[str, SiteKineticsParams] = {}
    for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
        v0 = raw[f"{site}_V0"]
        rho_c = raw["clonogen_density"]
        n0 = float(min(1e9, max(1e6, rho_c * v0)))
        out[site] = SiteKineticsParams(
            site_id=site,
            v0_cc=v0,
            rho_clon_per_cc=rho_c,
            n0_default=n0,
            alpha_s=raw[f"{site}_alpha_S"],
            rho_t_gy=raw[f"{site}_rho_T"],
            t_k_h=raw[f"{site}_T_k"],
            t_eff_h=raw[f"{site}_T_eff"],
            k_cap_mult=raw["carrying_capacity_mult"],
            eta_d=raw["doomed_volume_weight"],
            f_s0=simplex[0],
            f_r0=simplex[1],
            f_h0=simplex[2],
            kappa_r=raw["resistant_sens_mult"],
            oer_alpha=raw["oer_alpha"],
            oer_beta=raw["oer_beta"],
            t_half_t_h=raw["tumor_repair_half_time"],
            psi_r=raw["resistant_prolif_mult"],
            rho_r=raw["reox_resistant_share"],
            t_reox_h=raw["reox_half_time"],
            gamma_shrink=raw["shrinkage_reox_coeff"],
            t_clear_h=raw["doomed_clearance_half_time"],
            phi_stroma=raw["stromal_volume_fraction"],
        )
    return out


def _advance_rk4_segment(
    dur: Tensor,
    repop_on: bool,
    y: Tensor,
    *,
    dt_sub: float,
    inv_kcap: float,
    inv_n0: float,
    ln2_teff: float,
    psi_r: float,
    ln2_treox: float,
    gamma_shrink: float,
    rho_r: float,
    ln2_tclear: float,
) -> Tensor:
    max_dur = float(dur.max().item())
    if max_dur <= 0.0:
        return y
    steps = max(1, math.ceil(max_dur / dt_sub))
    h = dur / float(steps)
    h2 = 0.5 * h
    h6 = h / 6.0
    one_m_rho_r = 1.0 - rho_r
    z = torch.zeros_like(y[0])

    def rhs(st: Tensor) -> Tensor:
        nt = st[0] + st[1] + st[2]
        if repop_on:
            ls = ln2_teff * torch.clamp(1.0 - nt * inv_kcap, min=0.0)
            lr = psi_r * ls
        else:
            ls = z
            lr = z
        kr = ln2_treox * (1.0 + gamma_shrink * torch.clamp(1.0 - nt * inv_n0, min=0.0))
        kr_h = kr * st[2]
        return torch.stack((
            ls * st[0] + one_m_rho_r * kr_h,
            lr * st[1] + rho_r * kr_h,
            -kr_h,
            -ln2_tclear * st[3],
        ), dim=0)

    comp = torch.zeros_like(y)
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs(y + h2 * k1)
        k3 = rhs(y + h2 * k2)
        k4 = rhs(y + h * k3)
        delta = h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4) - comp
        y_next = torch.clamp(y + delta, min=0.0)
        comp = (y_next - y) - delta
        y = y_next
    return y


def simulate_tumor_ode_cuda(
    d_gy: Tensor,
    t_start_h: Tensor,
    dose_rate_gy_h: Tensor,
    kinetics: SiteKineticsParams,
    *,
    mask: Tensor | None = None,
    dt_sub: float = 0.25,
    n0_override: float | None = None,
) -> TumorOdeResult:
    """Simulate Hybrid Impulse-ODE across [B, n] schedules with exact mass/volume conservation."""
    if dt_sub <= 0.0 or not math.isfinite(dt_sub):
        raise ValueError(f"dt_sub must be finite and > 0, got {dt_sub}")
    with torch.inference_mode():
        d, t, _dr, m, tau = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        b_sz, n_fx = d.shape
        n0 = float(n0_override) if n0_override is not None else kinetics.n0_default
        if n0 <= 0.0 or not math.isfinite(n0):
            raise ValueError(f"Invalid clonogen count N0={n0}")

        v_stroma = kinetics.phi_stroma * kinetics.v0_cc
        kappa_vol = ((1.0 - kinetics.phi_stroma) * kinetics.v0_cc) / n0
        y = torch.stack((
            torch.full((b_sz,), kinetics.f_s0 * n0, dtype=d.dtype, device=d.device),
            torch.full((b_sz,), kinetics.f_r0 * n0, dtype=d.dtype, device=d.device),
            torch.full((b_sz,), kinetics.f_h0 * n0, dtype=d.dtype, device=d.device),
            torch.zeros((b_sz,), dtype=d.dtype, device=d.device),
        ), dim=0)
        mt = torch.zeros((b_sz,), dtype=d.dtype, device=d.device)
        t_prev_end = t[:, 0].clone() if n_fx > 0 else torch.zeros_like(mt)

        beta_s = kinetics.alpha_s / kinetics.rho_t_gy
        a_r, b_r = kinetics.kappa_r * kinetics.alpha_s, (kinetics.kappa_r**2) * beta_s
        a_h, b_h = kinetics.alpha_s / kinetics.oer_alpha, beta_s / (kinetics.oer_beta**2)
        mu_t = math.log(2.0) / kinetics.t_half_t_h
        tk_t = torch.tensor(kinetics.t_k_h, dtype=d.dtype, device=d.device)
        inv_kcap = 1.0 / (kinetics.k_cap_mult * n0)
        inv_n0 = 1.0 / n0
        ln2_teff = math.log(2.0) / kinetics.t_eff_h
        ln2_treox = math.log(2.0) / kinetics.t_reox_h
        ln2_tclear = math.log(2.0) / kinetics.t_clear_h

        max_cons_t = torch.zeros((), dtype=d.dtype, device=d.device)
        max_vjump_t = torch.zeros((), dtype=d.dtype, device=d.device)
        for i in range(n_fx):
            vi = m[:, i]
            if not bool(torch.any(vi)):
                continue
            ti = t[:, i]
            di = d[:, i]
            tau_i = tau[:, i]

            # 1. Event-split dark gap [t_prev_end, t_i] strictly at T_k (frozen on padded slots).
            seg_end = torch.where(vi & (ti > t_prev_end), ti, t_prev_end)
            dur1 = torch.clamp(torch.minimum(seg_end, tk_t) - t_prev_end, min=0.0)
            dur2 = torch.clamp(seg_end - torch.maximum(t_prev_end, tk_t), min=0.0)
            y = _advance_rk4_segment(
                dur1, False, y, dt_sub=dt_sub, inv_kcap=inv_kcap, inv_n0=inv_n0,
                ln2_teff=ln2_teff, psi_r=kinetics.psi_r, ln2_treox=ln2_treox,
                gamma_shrink=kinetics.gamma_shrink, rho_r=kinetics.rho_r, ln2_tclear=ln2_tclear,
            )
            y = _advance_rk4_segment(
                dur2, True, y, dt_sub=dt_sub, inv_kcap=inv_kcap, inv_n0=inv_n0,
                ln2_teff=ln2_teff, psi_r=kinetics.psi_r, ln2_treox=ln2_treox,
                gamma_shrink=kinetics.gamma_shrink, rho_r=kinetics.rho_r, ln2_tclear=ln2_tclear,
            )
            mt = mt * torch.exp(-mu_t * torch.clamp(seg_end - t_prev_end, min=0.0))

            # 2. Discrete beam-off radiation kill jump preserving N_tot & V_true at eta_D=1.0.
            ns, nr, nh, nd = y[0], y[1], y[2], y[3]
            active_i = vi & (di > 0.0)
            tot_before = ns + nr + nh + nd
            vol_before = v_stroma + kappa_vol * (ns + nr + nh + kinetics.eta_d * nd)

            x = torch.where(active_i, mu_t * tau_i, torch.zeros_like(di))
            phi_x, g_x = phi_safe_torch(x), g_safe_torch(x)
            dq = g_x * (di**2) + 2.0 * di * phi_x * mt
            sf_s = torch.exp(-(kinetics.alpha_s * di + beta_s * dq))
            sf_r = torch.exp(-(a_r * di + b_r * dq))
            sf_h = torch.exp(-(a_h * di + b_h * dq))

            killed = ns * (1.0 - sf_s) + nr * (1.0 - sf_r) + nh * (1.0 - sf_h)
            ns = torch.where(active_i, ns * sf_s, ns)
            nr = torch.where(active_i, nr * sf_r, nr)
            nh = torch.where(active_i, nh * sf_h, nh)
            nd = torch.where(active_i, nd + killed, nd)
            y = torch.stack((ns, nr, nh, nd), dim=0)
            mt = torch.where(active_i, mt * torch.exp(-x) + di * phi_x, mt)

            tot_after = ns + nr + nh + nd
            vol_after = v_stroma + kappa_vol * (ns + nr + nh + kinetics.eta_d * nd)
            cons = torch.where(
                active_i,
                torch.abs(tot_after - tot_before) / torch.clamp(tot_before, min=1.0),
                torch.zeros_like(tot_before),
            )
            vjump = torch.where(active_i, torch.abs(vol_after - vol_before), 0.0)
            max_cons_t = torch.maximum(max_cons_t, cons.max())
            max_vjump_t = torch.maximum(max_vjump_t, vjump.max())

            t_prev_end = torch.where(active_i, ti + tau_i, seg_end)

        ns, nr, nh, nd = y[0], y[1], y[2], y[3]
        n_surv = ns + nr + nh
        tcp_eot = torch.exp(-n_surv)
        return TumorOdeResult(
            n_s=ns, n_r=nr, n_h=nh, n_d=nd, n_surv=n_surv, tcp_eot=tcp_eot, m_t=mt,
            max_mass_conservation_err=float(max_cons_t.item()),
            max_vol_jump=float(max_vjump_t.item()),
        )
