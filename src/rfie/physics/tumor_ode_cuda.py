"""Vectorized Hybrid Impulse-ODE tumour kinetics across [B, n] schedules (PyTorch CUDA/CPU)."""

from __future__ import annotations

import csv
import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor

from rfie.config import MANIFEST_DIR
from rfie.physics.repair_cuda import g_safe_torch, phi_safe_torch, validate_schedule_tensors

_BLOCK_STEPS: int = 32
_GRAPH_CACHE_MAX: int = 8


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
class BatchedSiteKinetics:
    """Optional batched [B] Tensor overrides over a frozen SiteKineticsParams anchor."""

    base: SiteKineticsParams
    n0_default: float | Tensor | None = None
    alpha_s: float | Tensor | None = None
    rho_t_gy: float | Tensor | None = None
    t_k_h: float | Tensor | None = None
    t_eff_h: float | Tensor | None = None
    t_half_t_h: float | Tensor | None = None
    oer_alpha: float | Tensor | None = None
    oer_beta: float | Tensor | None = None
    f_s0: float | Tensor | None = None
    f_r0: float | Tensor | None = None
    f_h0: float | Tensor | None = None


def _kfield(kin: SiteKineticsParams | BatchedSiteKinetics, name: str) -> float | Tensor:
    if isinstance(kin, BatchedSiteKinetics):
        override = getattr(kin, name, None)
        val: float | Tensor = getattr(kin.base, name) if override is None else override
        return val
    return float(getattr(kin, name))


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


@dataclass
class _Rk4GraphEntry:
    graph: torch.cuda.CUDAGraph
    y: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
    h2: Tensor
    h6: Tensor
    p: Tensor  # [9, B]: ik, in0, lte, pr, ltr, gs, rr, omrr, ltc


_RK4_GRAPH_CACHE: OrderedDict[tuple[int, torch.dtype, int, bool], _Rk4GraphEntry] = OrderedDict()


@lru_cache(maxsize=4)
def _load_site_kinetics_cached(path: Path) -> dict[str, SiteKineticsParams]:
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
            site_id=site, v0_cc=v0, rho_clon_per_cc=rho_c, n0_default=n0,
            alpha_s=raw[f"{site}_alpha_S"], rho_t_gy=raw[f"{site}_rho_T"],
            t_k_h=raw[f"{site}_T_k"], t_eff_h=raw[f"{site}_T_eff"],
            k_cap_mult=raw["carrying_capacity_mult"], eta_d=raw["doomed_volume_weight"],
            f_s0=simplex[0], f_r0=simplex[1], f_h0=simplex[2],
            kappa_r=raw["resistant_sens_mult"], oer_alpha=raw["oer_alpha"],
            oer_beta=raw["oer_beta"], t_half_t_h=raw["tumor_repair_half_time"],
            psi_r=raw["resistant_prolif_mult"], rho_r=raw["reox_resistant_share"],
            t_reox_h=raw["reox_half_time"], gamma_shrink=raw["shrinkage_reox_coeff"],
            t_clear_h=raw["doomed_clearance_half_time"], phi_stroma=raw["stromal_volume_fraction"],
        )
    return out


def load_site_kinetics_dict(
    priors_csv_path: Path | None = None,
) -> dict[str, SiteKineticsParams]:
    """Load nominal site-specific and shared tumour kinetic anchors read-only."""
    path = (priors_csv_path or (MANIFEST_DIR / "tumor_kinetics_priors.csv")).resolve()
    return dict(_load_site_kinetics_cached(path))


def _bcast(val: float | Tensor, b_sz: int, dtype: torch.dtype, dev: torch.device) -> Tensor:
    if isinstance(val, (int, float)):
        return torch.full((b_sz,), float(val), dtype=dtype, device=dev)
    t = val.to(dtype=dtype, device=dev).reshape(-1)
    if t.numel() == 1:
        return t.expand(b_sz)
    if t.shape != (b_sz,):
        raise ValueError(f"Batched kinetics tensor shape {tuple(val.shape)} != ({b_sz},)")
    return t
def _rk4_step_unstacked(
    ns: Tensor, nr: Tensor, nh: Tensor, nd: Tensor,
    cs: Tensor, cr: Tensor, ch: Tensor, cd: Tensor,
    h2: Tensor, h6: Tensor, repop_on: bool, p: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    ik, in0, lte, pr, ltr, gs, rr, omrr, ltc = (p[k] for k in range(9))

    def rhs(
        s_v: Tensor, r_v: Tensor, h_v: Tensor, d_v: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        nt = s_v + r_v + h_v
        if repop_on:
            ls = lte * torch.clamp(1.0 - nt * ik, min=0.0)
            lr = pr * ls
        else:
            ls = lr = torch.zeros_like(nt)
        kr = ltr * (1.0 + gs * torch.clamp(1.0 - nt * in0, min=0.0))
        kr_h = kr * h_v
        return ls * s_v + omrr * kr_h, lr * r_v + rr * kr_h, -kr_h, -ltc * d_v

    k1s, k1r, k1h, k1d = rhs(ns, nr, nh, nd)
    k2s, k2r, k2h, k2d = rhs(ns + h2 * k1s, nr + h2 * k1r, nh + h2 * k1h, nd + h2 * k1d)
    k3s, k3r, k3h, k3d = rhs(ns + h2 * k2s, nr + h2 * k2r, nh + h2 * k2h, nd + h2 * k2d)
    h1 = 2.0 * h2
    k4s, k4r, k4h, k4d = rhs(ns + h1 * k3s, nr + h1 * k3r, nh + h1 * k3h, nd + h1 * k3d)
    ds = h6 * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) - cs
    dr = h6 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) - cr
    dh = h6 * (k1h + 2.0 * k2h + 2.0 * k3h + k4h) - ch
    dd = h6 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d) - cd
    ns_n, nr_n = torch.clamp(ns + ds, min=0.0), torch.clamp(nr + dr, min=0.0)
    nh_n, nd_n = torch.clamp(nh + dh, min=0.0), torch.clamp(nd + dd, min=0.0)
    return (
        ns_n, nr_n, nh_n, nd_n,
        (ns_n - ns) - ds, (nr_n - nr) - dr, (nh_n - nh) - dh, (nd_n - nd) - dd,
    )


def _get_or_capture_graph(
    b_sz: int, dtype: torch.dtype, dev: torch.device, repop_on: bool,
) -> _Rk4GraphEntry:
    key = (b_sz, dtype, int(dev.index or 0), repop_on)
    cached = _RK4_GRAPH_CACHE.get(key)
    if cached is not None:
        _RK4_GRAPH_CACHE.move_to_end(key)
        return cached
    with torch.no_grad():
        ns, nr, nh = (torch.ones((b_sz,), dtype=dtype, device=dev) for _ in range(3))
        nd, cs, cr, ch, cd, h2, h6 = (
            torch.zeros((b_sz,), dtype=dtype, device=dev) for _ in range(7)
        )
        p = torch.zeros((9, b_sz), dtype=dtype, device=dev)
        y_bufs = (ns, nr, nh, nd, cs, cr, ch, cd)
        stream = torch.cuda.Stream(device=dev)  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = _rk4_step_unstacked(ns, nr, nh, nd, cs, cr, ch, cd, h2, h6, repop_on, p)
        torch.cuda.current_stream(dev).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(_BLOCK_STEPS):
                r = _rk4_step_unstacked(ns, nr, nh, nd, cs, cr, ch, cd, h2, h6, repop_on, p)
                for dst, src in zip(y_bufs, r, strict=True):
                    dst.copy_(src)
    entry = _Rk4GraphEntry(graph=graph, y=y_bufs, h2=h2, h6=h6, p=p)
    _RK4_GRAPH_CACHE[key] = entry
    while len(_RK4_GRAPH_CACHE) > _GRAPH_CACHE_MAX:
        _RK4_GRAPH_CACHE.popitem(last=False)
    return entry
def _advance_rk4_segment(
    dur: Tensor, steps: int, repop_on: bool,
    ns: Tensor, nr: Tensor, nh: Tensor, nd: Tensor, p: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if steps <= 0:
        return ns, nr, nh, nd
    h = dur / float(steps)
    h2, h6 = 0.5 * h, h / 6.0
    cs, cr, ch, cd = (torch.zeros_like(ns) for _ in range(4))
    rem = steps
    if ns.is_cuda and steps >= _BLOCK_STEPS:
        try:
            ge = _get_or_capture_graph(ns.shape[0], ns.dtype, ns.device, repop_on)
            for dst, src in zip(ge.y[:4], (ns, nr, nh, nd), strict=True):
                dst.copy_(src)
            for c_buf in ge.y[4:]:
                c_buf.zero_()
            ge.h2.copy_(h2)
            ge.h6.copy_(h6)
            ge.p.copy_(p)
            for _ in range(steps // _BLOCK_STEPS):
                ge.graph.replay()
            ns, nr, nh, nd = (t.clone() for t in ge.y[:4])
            cs, cr, ch, cd = (t.clone() for t in ge.y[4:])
            rem = steps % _BLOCK_STEPS
        except Exception:
            rem = steps
    for _ in range(rem):
        ns, nr, nh, nd, cs, cr, ch, cd = _rk4_step_unstacked(
            ns, nr, nh, nd, cs, cr, ch, cd, h2, h6, repop_on, p
        )
    return ns, nr, nh, nd


def simulate_tumor_ode_cuda(
    d_gy: Tensor, t_start_h: Tensor, dose_rate_gy_h: Tensor,
    kinetics: SiteKineticsParams | BatchedSiteKinetics,
    *, mask: Tensor | None = None, dt_sub: float = 0.25, n0_override: float | Tensor | None = None,
) -> TumorOdeResult:
    """Simulate Hybrid Impulse-ODE across [B, n] schedules with exact mass/volume conservation."""
    if dt_sub <= 0.0 or not math.isfinite(dt_sub):
        raise ValueError(f"dt_sub must be finite and > 0, got {dt_sub}")
    with torch.inference_mode():
        d, t, _dr, m, tau = validate_schedule_tensors(d_gy, t_start_h, dose_rate_gy_h, mask)
        b_sz, n_fx = d.shape
        dt, dev = d.dtype, d.device
        def bc(name: str, override: float | Tensor | None = None) -> Tensor:
            return _bcast(_kfield(kinetics, name) if override is None else override, b_sz, dt, dev)

        n0 = bc("n0_default", n0_override)
        if bool(torch.any((~torch.isfinite(n0)) | (n0 <= 0.0))):
            raise ValueError("Clonogen count N0 must be finite and > 0")

        v0, phi_st, eta_d = bc("v0_cc"), bc("phi_stroma"), bc("eta_d")
        alpha_s, rho_t, t_k = bc("alpha_s"), bc("rho_t_gy"), bc("t_k_h")
        kappa_r, oer_a, oer_b = bc("kappa_r"), bc("oer_alpha"), bc("oer_beta")
        mu_t, rr = math.log(2.0) / bc("t_half_t_h"), bc("rho_r")
        p_ode = torch.stack((
            1.0 / (bc("k_cap_mult") * n0), 1.0 / n0, math.log(2.0) / bc("t_eff_h"), bc("psi_r"),
            math.log(2.0) / bc("t_reox_h"), bc("gamma_shrink"), rr, 1.0 - rr,
            math.log(2.0) / bc("t_clear_h"),
        ), dim=0)

        v_stroma, kappa_vol = phi_st * v0, ((1.0 - phi_st) * v0) / n0
        ns, nr, nh = bc("f_s0") * n0, bc("f_r0") * n0, bc("f_h0") * n0
        nd, mt = torch.zeros_like(ns), torch.zeros_like(ns)

        beta_s = alpha_s / rho_t
        a_r, b_r = kappa_r * alpha_s, (kappa_r**2) * beta_s
        a_h, b_h = alpha_s / oer_a, beta_s / (oer_b**2)

        if n_fx > 0:
            neg_inf = torch.full_like(t, float("-inf"))
            slot_end_m = torch.where(m, torch.where(d > 0.0, t + tau, t), neg_inf)
            prev_raw = torch.cat((t[:, :1], torch.cummax(slot_end_m[:, :-1], dim=1)[0]), dim=1)
            prev_end = torch.where(torch.isfinite(prev_raw), prev_raw, t[:, :1])
            seg_end_all = torch.where(m & (t > prev_end), t, prev_end)
            tk_col = t_k.unsqueeze(1)
            dur1_all = torch.clamp(torch.minimum(seg_end_all, tk_col) - prev_end, min=0.0)
            dur2_all = torch.clamp(seg_end_all - torch.maximum(prev_end, tk_col), min=0.0)
            gap_all = torch.clamp(seg_end_all - prev_end, min=0.0)
            s1_all = torch.where(dur1_all > 0.0, torch.ceil(dur1_all / dt_sub).to(torch.int64), 0)
            s2_all = torch.where(dur2_all > 0.0, torch.ceil(dur2_all / dt_sub).to(torch.int64), 0)
            meta = torch.stack((
                s1_all.amax(dim=0), s2_all.amax(dim=0), m.any(dim=0).to(torch.int64)
            ))
            s1_list, s2_list, col_active = meta.cpu().tolist()
        else:
            s1_list, s2_list, col_active = [], [], []
            dur1_all = dur2_all = gap_all = d

        max_cons_t = torch.zeros((), dtype=dt, device=dev)
        max_vjump_t = torch.zeros((), dtype=dt, device=dev)
        for i in range(n_fx):
            if not col_active[i]:
                continue
            ns, nr, nh, nd = _advance_rk4_segment(
                dur1_all[:, i], s1_list[i], False, ns, nr, nh, nd, p_ode
            )
            ns, nr, nh, nd = _advance_rk4_segment(
                dur2_all[:, i], s2_list[i], True, ns, nr, nh, nd, p_ode
            )
            mt = mt * torch.exp(-mu_t * gap_all[:, i])

            active_i = m[:, i] & (d[:, i] > 0.0)
            di, tot_before = d[:, i], ns + nr + nh + nd
            vol_before = v_stroma + kappa_vol * (ns + nr + nh + eta_d * nd)
            x = torch.where(active_i, mu_t * tau[:, i], 0.0)
            phi_x, g_x = phi_safe_torch(x), g_safe_torch(x)
            dq = g_x * (di**2) + 2.0 * di * phi_x * mt
            ns_new = ns * torch.exp(-(alpha_s * di + beta_s * dq))
            nr_new = nr * torch.exp(-(a_r * di + b_r * dq))
            nh_new = nh * torch.exp(-(a_h * di + b_h * dq))
            killed = (ns - ns_new) + (nr - nr_new) + (nh - nh_new)
            ns, nr = torch.where(active_i, ns_new, ns), torch.where(active_i, nr_new, nr)
            nh, nd = torch.where(active_i, nh_new, nh), torch.where(active_i, nd + killed, nd)
            mt = torch.where(active_i, mt * torch.exp(-x) + di * phi_x, mt)
            tot_after = ns + nr + nh + nd
            vol_after = v_stroma + kappa_vol * (ns + nr + nh + eta_d * nd)
            cons = torch.where(active_i, torch.abs(tot_after - tot_before) / torch.clamp(tot_before, min=1.0), 0.0)  # noqa: E501
            vjump = torch.where(active_i, torch.abs(vol_after - vol_before), 0.0)
            max_cons_t, max_vjump_t = torch.maximum(max_cons_t, cons.max()), torch.maximum(max_vjump_t, vjump.max())  # noqa: E501
        n_surv = ns + nr + nh
        return TumorOdeResult(
            n_s=ns, n_r=nr, n_h=nh, n_d=nd, n_surv=n_surv, tcp_eot=torch.exp(-n_surv), m_t=mt,
            max_mass_conservation_err=float(max_cons_t.item()), max_vol_jump=float(max_vjump_t.item()),  # noqa: E501
        )
