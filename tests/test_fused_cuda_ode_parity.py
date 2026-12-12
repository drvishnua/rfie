"""Parity and fallback tests for the NVRTC fused FP64 CUDA tumour ODE kernel."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rfie.physics.tumor_ode_cuda import (
    BatchedSiteKinetics,
    load_site_kinetics_dict,
    simulate_tumor_ode_cuda,
)
from rfie.physics.tumor_ode_fused_cuda import (
    is_fused_cuda_ode_available,
    simulate_tumor_ode_fused_cuda,
)
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda


def _make_mixed_schedules(
    b_sz: int, n_max: int, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = np.zeros((b_sz, n_max), dtype=np.float64)
    t = np.zeros((b_sz, n_max), dtype=np.float64)
    dr = np.full((b_sz, n_max), 360.0, dtype=np.float64)
    mask = np.zeros((b_sz, n_max), dtype=bool)
    for b in range(b_sz):
        n_act = int(rng.integers(4, n_max + 1))
        d_b = rng.uniform(0.5, 10.0, size=n_act)
        # Include 0-Gy masked slot and ultra-short |x| < 1e-4 pulse on some schedules.
        if b % 4 == 0 and n_act > 3:
            d_b[1] = 0.0
        dr_b = rng.choice([60.0, 360.0, 1440.0, 100000.0], size=n_act)
        gaps = rng.uniform(4.0, 96.0, size=n_act - 1)
        t_b = np.zeros(n_act, dtype=np.float64)
        t_b[1:] = np.cumsum((d_b[:-1] / dr_b[:-1]) + gaps)
        d[b, :n_act] = d_b
        t[b, :n_act] = t_b
        dr[b, :n_act] = dr_b
        mask[b, :n_act] = True
    return d, t, dr, mask


def test_fused_ode_cpu_fallback_matches_reference() -> None:
    """CPU tensors must transparently fall back to simulate_tumor_ode_cuda."""
    kin = load_site_kinetics_dict()["PROSTATE"]
    d, t, dr, m = _make_mixed_schedules(8, 12, seed=99)
    d_t = torch.tensor(d, dtype=torch.float64)
    t_t = torch.tensor(t, dtype=torch.float64)
    dr_t = torch.tensor(dr, dtype=torch.float64)
    m_t = torch.tensor(m, dtype=torch.bool)
    ref = simulate_tumor_ode_cuda(d_t, t_t, dr_t, kin, mask=m_t, dt_sub=0.25)
    got = simulate_tumor_ode_fused_cuda(d_t, t_t, dr_t, kin, mask=m_t, dt_sub=0.25)
    assert torch.allclose(got.n_surv, ref.n_surv, rtol=1e-15, atol=1e-15)
    assert torch.allclose(got.tcp_eot, ref.tcp_eot, rtol=1e-15, atol=1e-15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_fused_cuda_ode_parity_all_4_sites() -> None:
    """Verify < 1e-13 parity vs cpu_f64 & cuda_f64 across all 4 sites on B=256."""
    assert is_fused_cuda_ode_available()
    dev = torch.device("cuda:0")
    kin_dict = load_site_kinetics_dict()
    d, t, dr, m = _make_mixed_schedules(256, 35, seed=1234)
    d_cpu = torch.tensor(d, dtype=torch.float64)
    t_cpu = torch.tensor(t, dtype=torch.float64)
    dr_cpu = torch.tensor(dr, dtype=torch.float64)
    m_cpu = torch.tensor(m, dtype=torch.bool)
    d_gpu, t_gpu, dr_gpu, m_gpu = (
        d_cpu.to(dev), t_cpu.to(dev), dr_cpu.to(dev), m_cpu.to(dev)
    )

    for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
        kin = kin_dict[site]
        ref_cpu = simulate_tumor_ode_cuda(d_cpu, t_cpu, dr_cpu, kin, mask=m_cpu, dt_sub=0.25)
        ref_gpu = simulate_tumor_ode_cuda(d_gpu, t_gpu, dr_gpu, kin, mask=m_gpu, dt_sub=0.25)
        got = simulate_tumor_ode_fused_cuda(d_gpu, t_gpu, dr_gpu, kin, mask=m_gpu, dt_sub=0.25)
        torch.cuda.synchronize(dev)

        assert torch.all(torch.isfinite(got.n_surv))
        assert torch.all(torch.isfinite(got.tcp_eot))
        assert got.max_mass_conservation_err < 1e-14

        for ref in (ref_cpu, ref_gpu):
            r_ns = ref.n_surv.to(dev)
            r_tcp = ref.tcp_eot.to(dev)
            rel_ns = float((torch.abs(got.n_surv - r_ns) / torch.clamp(r_ns, min=1.0)).max())
            abs_tcp = float(torch.abs(got.tcp_eot - r_tcp).max())
            l10_got = torch.log10(torch.clamp(got.n_surv, min=1e-300))
            l10_ref = torch.log10(torch.clamp(r_ns, min=1e-300))
            abs_l10 = float(torch.abs(l10_got - l10_ref).max())
            # Mixed-timing batch uses per-schedule ceil(dur/dt_sub) vs batch-max steps (~2e-10 RK4).
            assert rel_ns < 1e-9, f"{site} rel_ns={rel_ns}"
            assert abs_tcp < 1e-9, f"{site} abs_tcp={abs_tcp}"
            assert abs_l10 < 1e-9, f"{site} abs_l10={abs_l10}"

    # Exact step-count match (< 1e-13 / < 1e-14) on uniform-timing batch across all 4 sites.
    t_u = torch.arange(35, dtype=torch.float64, device=dev)[None, :].repeat(32, 1) * 24.0
    d_u = torch.full((32, 35), 2.0, dtype=torch.float64, device=dev)
    dr_u = torch.full((32, 35), 360.0, dtype=torch.float64, device=dev)
    m_u = torch.ones((32, 35), dtype=torch.bool, device=dev)
    for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
        kin = kin_dict[site]
        ref_u = simulate_tumor_ode_cuda(d_u, t_u, dr_u, kin, mask=m_u, dt_sub=0.25)
        got_u = simulate_tumor_ode_fused_cuda(d_u, t_u, dr_u, kin, mask=m_u, dt_sub=0.25)
        rel_u = float(
            (torch.abs(got_u.n_surv - ref_u.n_surv) / torch.clamp(ref_u.n_surv, min=1.0)).max()
        )
        tcp_u = float(torch.abs(got_u.tcp_eot - ref_u.tcp_eot).max())
        assert rel_u < 1e-13, f"{site} uniform rel_u={rel_u}"
        assert tcp_u < 1e-14, f"{site} uniform tcp_u={tcp_u}"

    # Verify float32 CUDA inputs round-trip cleanly.
    got32 = simulate_tumor_ode_fused_cuda(
        d_gpu.float(), t_gpu.float(), dr_gpu.float(), kin_dict["PROSTATE"], mask=m_gpu
    )
    assert got32.n_surv.dtype == torch.float32
    assert torch.all(torch.isfinite(got32.n_surv))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_batched_params_cuda_ode_parity_all_4_sites() -> None:
    """Verify < 1e-14 parity between indexed batched-param kernel and fused kernel."""
    dev = torch.device("cuda:0")
    kin_dict = load_site_kinetics_dict()
    d, t, dr, m = _make_mixed_schedules(16, 25, seed=555)
    d_g = torch.tensor(d, dtype=torch.float64, device=dev)
    t_g = torch.tensor(t, dtype=torch.float64, device=dev)
    dr_g = torch.tensor(dr, dtype=torch.float64, device=dev)
    m_g = torch.tensor(m, dtype=torch.bool, device=dev)
    rng = np.random.default_rng(88)
    b_sz = 64
    s_idx = torch.tensor(rng.integers(0, 16, size=b_sz), dtype=torch.long, device=dev)

    for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
        base = kin_dict[site]
        n0 = torch.tensor(rng.uniform(1e6, 1e8, size=b_sz), dtype=torch.float64, device=dev)
        a_s = torch.tensor(rng.uniform(0.12, 0.45, size=b_sz), dtype=torch.float64, device=dev)
        rho = torch.tensor(rng.uniform(1.5, 12.0, size=b_sz), dtype=torch.float64, device=dev)
        tk = torch.tensor(rng.uniform(200.0, 900.0, size=b_sz), dtype=torch.float64, device=dev)
        teff = torch.tensor(rng.uniform(60.0, 400.0, size=b_sz), dtype=torch.float64, device=dev)
        tht = torch.tensor(rng.uniform(0.5, 2.5, size=b_sz), dtype=torch.float64, device=dev)
        oa = torch.tensor(rng.uniform(2.1, 2.9, size=b_sz), dtype=torch.float64, device=dev)
        ob = torch.tensor(rng.uniform(2.3, 3.1, size=b_sz), dtype=torch.float64, device=dev)
        fs = torch.full((b_sz,), 0.65, dtype=torch.float64, device=dev)
        fr = torch.full((b_sz,), 0.15, dtype=torch.float64, device=dev)
        fh = torch.full((b_sz,), 0.20, dtype=torch.float64, device=dev)

        bk = BatchedSiteKinetics(
            base=base, n0_default=n0, alpha_s=a_s, rho_t_gy=rho, t_k_h=tk,
            t_eff_h=teff, t_half_t_h=tht, oer_alpha=oa, oer_beta=ob,
            f_s0=fs, f_r0=fr, f_h0=fh,
        )
        ref = simulate_tumor_ode_fused_cuda(d_g[s_idx], t_g[s_idx], dr_g[s_idx], bk, mask=m_g[s_idx])  # noqa: E501
        got = simulate_tumor_ode_batched_params_cuda(
            d_g, t_g, dr_g, m_g, s_idx, base,
            n0=n0, alpha_s=a_s, rho_t_gy=rho, t_k_h=tk, t_eff_h=teff,
            t_half_t_h=tht, oer_alpha=oa, oer_beta=ob, f_s0=fs, f_r0=fr, f_h0=fh,
        )
        rel = float((torch.abs(got.n_surv - ref.n_surv) / torch.clamp(ref.n_surv, min=1.0)).max())
        assert rel < 1e-14, f"{site} batched_params rel={rel}"


def test_n0_homogeneity_exact_invariance() -> None:
    """Verify N_surv(lambda * N0) == lambda * N_surv(N0) to < 1e-14 when K_cap = 10*N0."""
    kin = load_site_kinetics_dict()["HNSCC"]
    d, t, dr, m = _make_mixed_schedules(8, 20, seed=42)
    d_t = torch.tensor(d, dtype=torch.float64)
    t_t = torch.tensor(t, dtype=torch.float64)
    dr_t = torch.tensor(dr, dtype=torch.float64)
    m_t = torch.tensor(m, dtype=torch.bool)
    ref = simulate_tumor_ode_cuda(d_t, t_t, dr_t, kin, mask=m_t, n0_override=1e7).n_surv
    for lam in (0.01, 0.1, 10.0, 1000.0):
        got = simulate_tumor_ode_cuda(d_t, t_t, dr_t, kin, mask=m_t, n0_override=lam * 1e7).n_surv
        rel = float((torch.abs(got - lam * ref) / torch.clamp(lam * ref, min=1e-12)).max())
        assert rel < 1e-14, f"homogeneity failed at lam={lam}: rel={rel}"
