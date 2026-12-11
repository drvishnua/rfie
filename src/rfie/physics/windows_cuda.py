"""Single-owner W_95/5 therapeutic-window & H2b finite-duration Brent projection solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from scipy import optimize
from torch import Tensor

from rfie.physics.ntcp_cuda import (
    OarModelSpec,
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_ntcp_cuda,
    load_ntcp_registry_specs,
    load_tier_b_dvhs,
)
from rfie.physics.objectives_cuda import (
    _REQUIRED_HNSCC_OPENKBP_OARS,
    CONFIG_SITE_MAP,
    _config_organ_specs,
)
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import (
    BatchedSiteKinetics,
    SiteKineticsParams,
    load_site_kinetics_dict,
    simulate_tumor_ode_cuda,
)


@dataclass(frozen=True)
class W95_5Result:
    """Result from W_95/5 therapeutic window solver holding gaps and dose rates fixed."""

    config_id: str
    site_id: str
    stratum: str
    attainable: bool
    status: str
    zero_dose_ntcp: float
    lambda_tcp95: float | None
    lambda_ntcp05: float | None
    w95_5_ratio: float | None
    limiting_oar_at_ntcp05: str | None


@dataclass(frozen=True)
class H2bProjectionResult:
    """Result from single-owner H2b finite-duration Brent projection (Delta_Q = Q(S1) - Q(S2))."""

    lambda_star: float
    bed_residual_gy: float
    delta_q_t_eff_gy2: float
    delta_q_tilde_o_eff_gy2: float
    rho_o_h2b_gy: float
    shift_pct: float
    flag: str


@dataclass(frozen=True)
class H2bSingularityCheck:
    """Gate 3 distinct-schedule singularity verification result."""

    l2_distance_gy: float
    delta_q_t_eff_gy2: float
    delta_q_tilde_o_eff_gy2: float
    flag: str


def make_mon_fri_schedule_tensors(
    n_fx: int,
    dose_per_fx_gy: float = 2.0,
    dose_rate_gy_h: float = 360.0,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build standard Mon-Fri schedule (d_ref, gaps_h, dr) matching Gate 5 reference."""
    dev = device or torch.device("cpu")
    d_ref = torch.full((n_fx,), dose_per_fx_gy, dtype=dtype, device=dev)
    dr = torch.full((n_fx,), dose_rate_gy_h, dtype=dtype, device=dev)
    gaps = torch.tensor(
        [72.0 if (i % 5 == 4) else 24.0 for i in range(max(0, n_fx - 1))],
        dtype=dtype,
        device=dev,
    )
    return d_ref, gaps, dr


def _build_scaled_schedules(
    lambdas: Tensor, d_ref: Tensor, gaps_h: Tensor, dr: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    lam_col = lambdas.to(dtype=d_ref.dtype, device=d_ref.device).unsqueeze(1)
    d_mat = lam_col * d_ref.unsqueeze(0)
    dr_mat = dr.unsqueeze(0).expand_as(d_mat)
    _b_sz, n_fx = d_mat.shape
    t_mat = torch.zeros_like(d_mat)
    if n_fx > 1:
        tau_prev = d_mat[:, :-1] / dr_mat[:, :-1]
        t_mat[:, 1:] = torch.cumsum(tau_prev + gaps_h.unsqueeze(0), dim=1)
    return d_mat, t_mat, dr_mat


def _eval_batch_tcp_ntcp(
    config_id: str,
    d_mat: Tensor,
    t_mat: Tensor,
    dr_mat: Tensor,
    kin: SiteKineticsParams | BatchedSiteKinetics,
    org_rows: list[tuple[str, OarModelSpec, Tensor, Tensor]],
    *,
    dt_sub: float,
    n0_override: float | Tensor | None,
    dvhs: dict[str, dict[str, list[float]]],
    custom_dvhs: dict[str, tuple[Tensor, Tensor]] | None = None,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    dt, dev = d_mat.dtype, d_mat.device
    ode_res = simulate_tumor_ode_cuda(
        d_mat, t_mat, dr_mat, kin, dt_sub=dt_sub, n0_override=n0_override
    )
    ntcp_map: dict[str, Tensor] = {}
    for oid, sp, s_def, v_def in org_rows:
        s_o, v_o = custom_dvhs[oid] if (custom_dvhs and oid in custom_dvhs) else (s_def, v_def)
        s_t, v_t = s_o.to(dtype=dt, device=dev), v_o.to(dtype=dt, device=dev)
        if sp.model_family == "LKB":
            assert sp.td50_gy and sp.m_val and sp.n_val
            ntcp_o, _ = eval_lkb_ntcp_cuda(
                d_mat, t_mat, dr_mat, s_t, v_t,
                sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy, sp.t_half_o_h,
            )
        elif oid == "swallowing_spcm_sgl":
            if custom_dvhs and "swallowing_sgl" in custom_dvhs:
                s2_r, v2_r = custom_dvhs["swallowing_sgl"]
                s2, v2 = s2_r.to(dtype=dt, device=dev), v2_r.to(dtype=dt, device=dev)
            else:
                sgl = dvhs["HNSCC_HYBRID_swallowing_sgl"]
                s2 = torch.tensor(sgl["s_Ok"], dtype=dt, device=dev)
                v2 = torch.tensor(sgl["v_Ok"], dtype=dt, device=dev)
            ntcp_o = eval_christianen_logistic_cuda(d_mat, s_t, v_t, s2, v2)
        elif oid == "esophagus_acute_crt_huang2012":
            ntcp_o = eval_huang_logistic_cuda(d_mat, s_t, v_t)
        else:
            raise ValueError(f"Unsupported OAR model {oid!r} ({sp.model_family!r}) in W_95/5")
        ntcp_map[oid] = ntcp_o
    ntcp_stack = torch.stack(list(ntcp_map.values()), dim=1)
    ntcp_max = ntcp_stack.amax(dim=1)
    return ode_res.tcp_eot, ntcp_map, ntcp_max


def solve_w95_5_window_cuda(
    config_id: str,
    d_ref_gy: Tensor,
    gaps_h: Tensor,
    dr_gy_h: Tensor,
    *,
    stratum: str = "Moderate_Sparing",
    kinetics: SiteKineticsParams | BatchedSiteKinetics | None = None,
    custom_dvhs: dict[str, tuple[Tensor, Tensor]] | None = None,
    n0_override: float | Tensor | None = None,
    dt_sub: float = 0.25,
    allow_synthetic_hnscc_smoke: bool = False,
) -> W95_5Result:
    """Solve W_95/5 = lambda(NTCP_max=0.05) / lambda(TCP_EoT=0.95) holding gaps/D_dot fixed."""
    if config_id not in CONFIG_SITE_MAP:
        raise ValueError(f"Unknown config_id {config_id!r}")
    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid") and not allow_synthetic_hnscc_smoke:
        missing = [
            o for o in _REQUIRED_HNSCC_OPENKBP_OARS
            if not custom_dvhs or o not in custom_dvhs
        ]
        if missing:
            raise ValueError(
                f"{config_id} requires real OpenKBP custom_dvhs for {missing}; "
                "pass allow_synthetic_hnscc_smoke=True only for synthetic smoke tests"
            )
    site = CONFIG_SITE_MAP[config_id]
    dt, dev = d_ref_gy.dtype, d_ref_gy.device
    kin = kinetics if kinetics is not None else load_site_kinetics_dict()[site]
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    dvhs = load_tier_b_dvhs(stratum)
    org_rows = _config_organ_specs(config_id, specs, dvhs)

    # 1. Always screen zero-dose baseline first.
    z_lam = torch.zeros((1,), dtype=dt, device=dev)
    d0, t0, dr0 = _build_scaled_schedules(z_lam, d_ref_gy, gaps_h, dr_gy_h)
    _, z_map, z_max_t = _eval_batch_tcp_ntcp(
        config_id, d0, t0, dr0, kin, org_rows, dt_sub=dt_sub,
        n0_override=n0_override, dvhs=dvhs, custom_dvhs=custom_dvhs,
    )
    ntcp_zero = float(z_max_t[0].item())
    lim_zero = max(z_map, key=lambda k: float(z_map[k][0].item()))
    if ntcp_zero > 0.05:
        status_msg = (
            f"UNATTAINABLE_BASELINE_GT_5PCT (zero-dose NTCP_max={ntcp_zero * 100:.2f}% > 5%)"
        )
        return W95_5Result(
            config_id=config_id, site_id=site, stratum=stratum, attainable=False,
            status=status_msg, zero_dose_ntcp=ntcp_zero,
            lambda_tcp95=None, lambda_ntcp05=None,
            w95_5_ratio=None, limiting_oar_at_ntcp05=lim_zero,
        )

    # 2. Batched coarse grid scan (B=64) to bracket roots tightly before Brent refinement.
    grid_lams = torch.linspace(0.2, 2.5, 64, dtype=dt, device=dev)
    dg, tg, drg = _build_scaled_schedules(grid_lams, d_ref_gy, gaps_h, dr_gy_h)
    g_tcp, _, g_ntcp = _eval_batch_tcp_ntcp(
        config_id, dg, tg, drg, kin, org_rows, dt_sub=dt_sub,
        n0_override=n0_override, dvhs=dvhs, custom_dvhs=custom_dvhs,
    )
    grid_vals = (g_tcp, g_ntcp)

    def _eval_scalar(lam: float) -> tuple[tuple[float, float], str]:
        dm, tm, drm = _build_scaled_schedules(
            torch.tensor([lam], dtype=dt, device=dev), d_ref_gy, gaps_h, dr_gy_h
        )
        tc, nm, nmx = _eval_batch_tcp_ntcp(
            config_id, dm, tm, drm, kin, org_rows, dt_sub=dt_sub,
            n0_override=n0_override, dvhs=dvhs, custom_dvhs=custom_dvhs,
        )
        lim = max(nm, key=lambda k: float(nm[k][0].item()))
        return (float(tc[0].item()), float(nmx[0].item())), lim

    def _solve_root(idx_out: int, target: float) -> float | None:
        vals = grid_vals[idx_out] - target
        cross = torch.nonzero(vals[:-1] * vals[1:] <= 0.0, as_tuple=False).flatten()
        if cross.numel() > 0:
            idx0 = int(cross[0].item())
            lo, hi = float(grid_lams[idx0].item()), float(grid_lams[idx0 + 1].item())
        else:
            lo, hi = 0.05, 5.0
            f_lo = _eval_scalar(lo)[0][idx_out] - target
            f_hi = _eval_scalar(hi)[0][idx_out] - target
            if f_lo * f_hi > 0.0:
                return None
        return float(
            optimize.brentq(
                lambda lv: _eval_scalar(float(lv))[0][idx_out] - target, lo, hi, xtol=1e-6
            )
        )

    lam_t95 = _solve_root(0, 0.95)
    lam_n05 = _solve_root(1, 0.05)
    lim_at_05 = _eval_scalar(lam_n05)[1] if lam_n05 is not None else lim_zero
    ratio = (lam_n05 / lam_t95) if (lam_t95 is not None and lam_n05 is not None) else None
    return W95_5Result(
        config_id=config_id, site_id=site, stratum=stratum,
        attainable=(ratio is not None), status="RESOLVED" if ratio is not None else "CENSORED",
        zero_dose_ntcp=ntcp_zero, lambda_tcp95=lam_t95, lambda_ntcp05=lam_n05,
        w95_5_ratio=ratio, limiting_oar_at_ntcp05=lim_at_05,
    )


def solve_h2b_projection_cuda(
    w_vec: Tensor,
    d_ref_gy: Tensor,
    t_start_h: Tensor,
    dr_gy_h: Tensor,
    *,
    t_half_t_h: float,
    t_half_o_h: float,
    rho_t_gy: float = 10.0,
    s_o: float = 0.60,
    bed_tol_gy: float = 1.0e-10,
) -> H2bProjectionResult:
    """Single-owner H2b finite-duration Brent solver (Delta_Q = Q(S1_cand) - Q(S2_ref))."""
    w = w_vec.to(dtype=torch.float64)
    d_ref = d_ref_gy.to(dtype=torch.float64)
    t_v = t_start_h.to(dtype=torch.float64)
    dr_v = dr_gy_h.to(dtype=torch.float64)

    q_t_ref = float(markov_lea_catcheside_cuda(d_ref, t_v, dr_v, t_half_t_h).q_eff_total[0].item())
    q_o_ref = float(markov_lea_catcheside_cuda(d_ref, t_v, dr_v, t_half_o_h).q_eff_total[0].item())
    b_target = float(torch.sum(d_ref).item()) + q_t_ref / rho_t_gy

    def _bed_res(lam: float) -> float:
        d_c = float(lam) * w
        q_c = float(markov_lea_catcheside_cuda(d_c, t_v, dr_v, t_half_t_h).q_eff_total[0].item())
        return float(torch.sum(d_c).item()) + q_c / rho_t_gy - b_target

    lam_star = float(optimize.brentq(_bed_res, 1e-4, 20.0, xtol=1e-13, rtol=1e-13))
    d_nu = lam_star * w
    bed_err = abs(_bed_res(lam_star))
    if bed_err > bed_tol_gy:
        raise RuntimeError(f"H2b BED residual {bed_err:.3e} exceeded {bed_tol_gy:.3e}")

    q_t_nu = float(markov_lea_catcheside_cuda(d_nu, t_v, dr_v, t_half_t_h).q_eff_total[0].item())
    q_o_nu = float(markov_lea_catcheside_cuda(d_nu, t_v, dr_v, t_half_o_h).q_eff_total[0].item())
    dq_t = q_t_nu - q_t_ref
    dq_o = q_o_nu - q_o_ref
    if abs(dq_t) <= 1.0e-10:
        return H2bProjectionResult(
            lambda_star=lam_star, bed_residual_gy=bed_err, delta_q_t_eff_gy2=dq_t,
            delta_q_tilde_o_eff_gy2=dq_o, rho_o_h2b_gy=float("nan"), shift_pct=float("nan"),
            flag="SINGULAR_DENOMINATOR_NO_CROSSOVER",
        )
    rho_h2b = s_o * rho_t_gy * (dq_o / dq_t)
    shift_pct = (rho_h2b / (s_o * rho_t_gy) - 1.0) * 100.0
    flag = "UNIFORM_SIGN_ALL_POSITIVE_RHO_O" if rho_h2b <= 0.0 else "VALID_CROSSOVER"
    return H2bProjectionResult(
        lambda_star=lam_star, bed_residual_gy=bed_err, delta_q_t_eff_gy2=dq_t,
        delta_q_tilde_o_eff_gy2=dq_o, rho_o_h2b_gy=rho_h2b, shift_pct=shift_pct, flag=flag,
    )


def verify_h2b_distinct_singularity_cuda(
    *,
    dt_start_h: float = 4.0,
    dr_gy_h: float = 360.0,
    t_half_t_h: float = 1.0,
    t_half_o_h: float = 3.5,
) -> H2bSingularityCheck:
    """Reproduce Gate 3 distinct-schedule singularity (S1 alternating vs S2 two-block)."""
    n10 = 10
    w_alt = torch.tensor([1.6, 0.4] * 5, dtype=torch.float64)
    d_ref = torch.full((n10,), 2.0, dtype=torch.float64)
    t4 = torch.arange(n10, dtype=torch.float64) * dt_start_h
    dr10 = torch.full((n10,), dr_gy_h, dtype=torch.float64)
    cell = solve_h2b_projection_cuda(
        w_alt, d_ref, t4, dr10, t_half_t_h=t_half_t_h, t_half_o_h=t_half_o_h
    )
    s1 = cell.lambda_star * w_alt
    d1 = float(torch.sum(s1).item())
    qt1 = float(markov_lea_catcheside_cuda(s1, t4, dr10, t_half_t_h).q_eff_total[0].item())
    qo1 = float(markov_lea_catcheside_cuda(s1, t4, dr10, t_half_o_h).q_eff_total[0].item())

    def _root_a(a_val: float) -> float:
        a_f = float(a_val)
        s_cand = torch.tensor([a_f] * 5 + [d1 / 5.0 - a_f] * 5, dtype=torch.float64)
        q_val = float(
            markov_lea_catcheside_cuda(s_cand, t4, dr10, t_half_t_h).q_eff_total[0].item()
        )
        return q_val - qt1

    a_star = float(optimize.brentq(_root_a, d1 / 10.0, d1 / 5.0 - 0.1, xtol=1e-14, rtol=1e-14))
    s2 = torch.tensor([a_star] * 5 + [d1 / 5.0 - a_star] * 5, dtype=torch.float64)
    qt2 = float(markov_lea_catcheside_cuda(s2, t4, dr10, t_half_t_h).q_eff_total[0].item())
    qo2 = float(markov_lea_catcheside_cuda(s2, t4, dr10, t_half_o_h).q_eff_total[0].item())
    l2_dist = float(torch.linalg.norm(s1 - s2).item())
    dq_t = qt1 - qt2
    dq_o = qo1 - qo2
    flag = "SINGULAR_DENOMINATOR_NO_CROSSOVER" if abs(dq_t) <= 1.0e-10 else "NON_SINGULAR"
    assert math.isfinite(l2_dist)
    return H2bSingularityCheck(
        l2_distance_gy=l2_dist, delta_q_t_eff_gy2=dq_t, delta_q_tilde_o_eff_gy2=dq_o, flag=flag,
    )
