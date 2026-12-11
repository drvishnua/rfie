"""Deterministic unit tests for Phase 2 PyTorch repair, survival, ODE, and NTCP modules.

PyTorch/CUDA tests execute in an isolated subprocess so loading CUDA DLLs (~600+ MB
process RSS on Windows) cannot contaminate sibling memory-bounded benchmarks in pytest.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _invoke_isolated(case_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Isolated physics test {case_name!r} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_x0_taylor_guard_and_schedule_validation() -> None:
    """Zero-duration x=0 yields exact limits with zero warnings; overlap/NaN raise ValueError."""
    _invoke_isolated("x0_and_validation")


def test_end_to_start_gap_vs_bruteforce_and_cuda_parity() -> None:
    """Markov O(n) repair matches naive O(n^2) end-to-start integral < 1e-12 (CPU & CUDA)."""
    _invoke_isolated("repair_parity")


def test_four_survival_kernels_and_geff_flags() -> None:
    """Verify LQ (exact) vs LQL/USC(C0,C1)/IndRep (explicit G_eff flag) analytical math."""
    _invoke_isolated("survival_kernels")


def test_hybrid_ode_conservation_and_all4sites_parity() -> None:
    """Hybrid ODE conserves mass/volume at eta_D=1 and matches preregistration CPU ODE."""
    _invoke_isolated("hybrid_ode")


def test_ntcp_lkb_order_non_pooling_guard_and_huang_w95_5() -> None:
    """Verify analytical LKB order, Belderbos+Huang rejection, and Huang zero-dose flag."""
    _invoke_isolated("ntcp_and_w95_5")


def _run_isolated_case(case_name: str) -> None:
    import importlib.util
    import math
    import warnings
    from typing import Any

    import numpy as np
    import pytest
    import torch

    from rfie.config import MANIFEST_DIR, PREREG_LOCK_DIR
    from rfie.physics.ntcp_cuda import (
        check_w95_5_attainability_cuda,
        eval_christianen_logistic_cuda,
        eval_huang_logistic_cuda,
        eval_lkb_ntcp_cuda,
        eval_p_plus_indep_cuda,
        load_tier_b_dvhs,
        load_tier_b_moderate_dvhs,
    )
    from rfie.physics.repair_cuda import (
        g_safe_torch,
        markov_lea_catcheside_cuda,
        phi_safe_torch,
        scale_q_eff_bins,
    )
    from rfie.physics.survival_cuda import (
        eval_survival_indrep_cuda,
        eval_survival_lq_cuda,
        eval_survival_lql_cuda,
        eval_survival_usc_cuda,
    )
    from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict, simulate_tumor_ode_cuda

    def _load_prereg() -> Any:
        spec = importlib.util.spec_from_file_location(
            "verify_rfie_v3_4_9a", PREREG_LOCK_DIR / "verify_rfie_v3_4_9a.py"
        )
        assert spec is not None and spec.loader is not None
        mod: Any = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.MANIFEST_DIR = MANIFEST_DIR
        return mod

    if case_name == "x0_and_validation":
        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always")
            x = torch.tensor([0.0, 1e-7, -1e-6, 0.5, 3.0], dtype=torch.float64)
            p, g = phi_safe_torch(x), g_safe_torch(x)
            assert math.isclose(float(p[0]), 1.0, abs_tol=1e-15)
            assert math.isclose(float(g[0]), 1.0, abs_tol=1e-15)
            assert bool(torch.all(torch.isfinite(p))) and bool(torch.all(torch.isfinite(g)))
        assert len(wlog) == 0

        d = torch.tensor([[2.0, 2.0]], dtype=torch.float64)
        t_overlap = torch.tensor([[0.0, 0.4]], dtype=torch.float64)
        dr_slow = torch.tensor([[4.0, 4.0]], dtype=torch.float64)
        with pytest.raises(ValueError, match="Overlapping"):
            markov_lea_catcheside_cuda(d, t_overlap, dr_slow, 2.0)
        with pytest.raises(ValueError, match="Negative"):
            markov_lea_catcheside_cuda(
                torch.tensor([[-1.0]]), torch.tensor([[0.0]]), torch.tensor([[10.0]]), 2.0
            )
        with pytest.raises(ValueError, match="Non-positive"):
            markov_lea_catcheside_cuda(
                torch.tensor([[2.0]]), torch.tensor([[0.0]]), torch.tensor([[0.0]]), 2.0
            )
        with pytest.raises(ValueError, match="Non-finite"):
            markov_lea_catcheside_cuda(
                torch.tensor([[float("nan")]]), torch.tensor([[0.0]]), torch.tensor([[10.0]]), 2.0
            )
        with pytest.raises(ValueError, match="Non-monotonic"):
            markov_lea_catcheside_cuda(
                torch.tensor([[2.0, 0.0, 2.0]], dtype=torch.float64),
                torch.tensor([[0.0, 48.0, 24.0]], dtype=torch.float64),
                torch.tensor([[360.0, 360.0, 360.0]], dtype=torch.float64),
                2.0,
            )
        with pytest.raises(ValueError, match="Non-monotonic"):
            markov_lea_catcheside_cuda(
                torch.tensor([[2.0, 0.0, 2.0]], dtype=torch.float64),
                torch.tensor([[48.0, 0.0, 24.0]], dtype=torch.float64),
                torch.tensor([[360.0, 360.0, 360.0]], dtype=torch.float64),
                2.0,
                mask=torch.tensor([[True, False, True]]),
            )
        ok_sparse = markov_lea_catcheside_cuda(
            torch.tensor([[0.0, 2.0, 0.0, 2.0]], dtype=torch.float64),
            torch.tensor([[999.0, 0.0, 999.0, 24.0]], dtype=torch.float64),
            torch.tensor([[360.0, 360.0, 360.0, 360.0]], dtype=torch.float64),
            2.0,
            mask=torch.tensor([[False, True, False, True]]),
        )
        assert math.isclose(float(ok_sparse.q_eff_total[0]), 8.0, rel_tol=1e-3)
        s_one = torch.full((20,), 0.5, dtype=torch.float64)
        v_one = torch.full((20,), 0.05, dtype=torch.float64)
        with pytest.raises(ValueError, match="Negative"):
            eval_christianen_logistic_cuda(
                torch.tensor([[-1.0, 2.0]], dtype=torch.float64), s_one, v_one, s_one, v_one
            )
        with pytest.raises(ValueError, match="Non-finite"):
            eval_christianen_logistic_cuda(
                torch.tensor([[float("nan"), 2.0]], dtype=torch.float64),
                s_one, v_one, s_one, v_one,
            )
        with pytest.raises(ValueError, match="mask shape"):
            eval_christianen_logistic_cuda(
                torch.tensor([[2.0, 2.0]], dtype=torch.float64),
                s_one, v_one, s_one, v_one,
                mask=torch.tensor([[True]]),
            )
        return

    if case_name == "repair_parity":
        prereg = _load_prereg()
        d_np = np.array([[2.0, 0.0, 4.0, 6.0], [3.5, 5.0, 0.0, 0.0]], dtype=np.float64)
        t_np = np.array([[0.0, 24.0, 28.0, 52.0], [0.0, 4.05, 24.0, 48.0]], dtype=np.float64)
        dr_np = np.array(
            [[60.0, 60.0, 120.0, 360.0], [35.0, 100.0, 100.0, 100.0]], dtype=np.float64
        )
        m_np = np.array([[True, True, True, True], [True, True, False, False]])
        res_cpu = markov_lea_catcheside_cuda(
            torch.tensor(d_np), torch.tensor(t_np), torch.tensor(dr_np), 1.5, torch.tensor(m_np)
        )
        for b in range(2):
            ref_q = prereg.q_eff_bruteforce(
                d_np[b, m_np[b]], t_np[b, m_np[b]], dr_np[b, m_np[b]], 1.5
            )
            assert math.isclose(float(res_cpu.q_eff_total[b]), ref_q, abs_tol=1e-12)
        s_b = torch.tensor([0.2, 0.8], dtype=torch.float64)
        scaled = scale_q_eff_bins(s_b, res_cpu.q_eff_total)
        assert torch.allclose(scaled, (s_b.unsqueeze(0) ** 2) * res_cpu.q_eff_total.unsqueeze(-1),
                              atol=1e-12)
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            res_gpu = markov_lea_catcheside_cuda(
                torch.tensor(d_np, device=dev), torch.tensor(t_np, device=dev),
                torch.tensor(dr_np, device=dev), 1.5, torch.tensor(m_np, device=dev),
            )
            assert float(torch.abs(res_gpu.q_eff_total.cpu() - res_cpu.q_eff_total).max()) < 1e-12
        return

    if case_name == "survival_kernels":
        d = torch.tensor([[2.0, 10.0]], dtype=torch.float64)
        t = torch.tensor([[0.0, 24.0]], dtype=torch.float64)
        dr = torch.tensor([[1.0e9, 1.0e9]], dtype=torch.float64)
        lq = eval_survival_lq_cuda(d, t, dr, 0.3, 0.03, 2.0)
        lql = eval_survival_lql_cuda(d, t, dr, 0.3, 0.03, 2.0, delta_lql=0.1)
        usc_c1 = eval_survival_usc_cuda(d, t, dr, 0.3, 0.03, 2.0, d_t_gy=6.2, mode="C1")
        usc_c0 = eval_survival_usc_cuda(d, t, dr, 0.3, 0.03, 2.0, d_t_gy=6.2, mode="C0", d0_gy=1.5)
        ind = eval_survival_indrep_cuda(d, t, dr, 0.25, 3.0, 0.18, 0.025, 2.0)
        assert lq.uses_geff_approximation is False
        assert all(k.uses_geff_approximation is True for k in (lql, usc_c1, usc_c0, ind))
        assert math.isclose(float(lq.neg_ln_sf_per_fx[0, 0]), 0.3 * 2.0 + 0.03 * 4.0, rel_tol=1e-10)
        assert float(lql.neg_ln_sf_per_fx[0, 1]) < float(lq.neg_ln_sf_per_fx[0, 1])
        assert float(usc_c1.neg_ln_sf_per_fx[0, 1]) < float(lq.neg_ln_sf_per_fx[0, 1])
        assert math.isclose(
            float(usc_c0.neg_ln_sf_per_fx[0, 0]), float(lq.neg_ln_sf_per_fx[0, 0]), rel_tol=1e-12
        )
        return

    if case_name == "hybrid_ode":
        prereg = _load_prereg()
        prereg_tk = prereg.load_tumor_kinetics_manifest()
        tk_dict = load_site_kinetics_dict()
        d_np, t_np, dr_np, _ = prereg.make_mon_fri(30)
        d_t = torch.tensor(d_np, dtype=torch.float64).unsqueeze(0)
        t_t = torch.tensor(t_np, dtype=torch.float64).unsqueeze(0)
        dr_t = torch.tensor(dr_np, dtype=torch.float64).unsqueeze(0)
        for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
            ns_ref, tcp_ref, _, _ = prereg.sim_hybrid_ode(
                d_np, t_np, dr_np, prereg_tk, site=site, dt_sub=0.25
            )
            res = simulate_tumor_ode_cuda(d_t, t_t, dr_t, tk_dict[site], dt_sub=0.25)
            assert res.max_mass_conservation_err <= 1e-12 and res.max_vol_jump <= 1e-12
            assert math.isclose(float(res.tcp_eot[0]), tcp_ref, abs_tol=1e-12)
            assert math.isclose(float(res.n_surv[0]), ns_ref, rel_tol=1e-12)
            if torch.cuda.is_available():
                dev = torch.device("cuda:0")
                res_g = simulate_tumor_ode_cuda(
                    d_t.to(dev), t_t.to(dev), dr_t.to(dev), tk_dict[site], dt_sub=0.25
                )
                assert math.isclose(float(res_g.tcp_eot[0]), tcp_ref, abs_tol=1e-12)
        return

    if case_name == "ntcp_and_w95_5":
        prereg = _load_prereg()
        d = torch.full((1, 35), 2.0, dtype=torch.float64)
        t = torch.arange(35, dtype=torch.float64).unsqueeze(0) * 24.0
        dr = torch.full((1, 35), 1.0e9, dtype=torch.float64)
        s_b, v_b = torch.full((20,), 0.8, dtype=torch.float64), torch.full((20,), 0.05)
        ntcp_c, geud_c = eval_lkb_ntcp_cuda(d, t, dr, s_b, v_b, 66.5, 0.175, 0.05, 2.0, 0.2)
        eqd2_closed = (0.8 * 70.0 + (0.8**2) * (35.0 * 4.0) / 2.0) / 2.0
        assert math.isclose(float(geud_c[0]), eqd2_closed, rel_tol=1e-7) and float(ntcp_c[0]) > 0.0
        ntcp_inc, geud_inc = eval_lkb_ntcp_cuda(d, t, dr, s_b, v_b, 66.5, 0.175, 0.05, 2.0, 3.5)
        ref_n, ref_g = prereg.lkb_ntcp_from_schedule(
            d[0].numpy(), t[0].numpy(), dr[0].numpy(), s_b.numpy(), v_b.numpy(),
            66.5, 0.175, 0.05, 2.0, 3.5,
        )
        assert math.isclose(float(geud_inc[0]), ref_g, abs_tol=1e-12)
        assert math.isclose(float(ntcp_inc[0]), ref_n, abs_tol=1e-12)
        with pytest.raises(ValueError, match="Belderbos"):
            eval_p_plus_indep_cuda(
                torch.tensor([0.9], dtype=torch.float64),
                {
                    "esophagus_acute_rt_alone_belderbos2005": torch.tensor([0.1]),
                    "esophagus_acute_crt_huang2012": torch.tensor([0.2]),
                },
            )
        dvhs = load_tier_b_moderate_dvhs()
        s_es = torch.tensor(dvhs["NSCLC_esophagus_acute"]["s_Ok"], dtype=torch.float64)
        v_es = torch.tensor(dvhs["NSCLC_esophagus_acute"]["v_Ok"], dtype=torch.float64)
        z_h = eval_huang_logistic_cuda(torch.zeros((1, 1), dtype=torch.float64), s_es, v_es)
        att, msg, z_val = check_w95_5_attainability_cuda({"esophagus_acute_crt_huang2012": z_h})
        assert att is False and "UNATTAINABLE_BASELINE_GT_5PCT" in msg
        assert math.isclose(z_val, 1.0 / (1.0 + math.exp(1.63)), rel_tol=1e-12)
        ch = eval_christianen_logistic_cuda(
            d,
            torch.tensor(dvhs["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64),
            torch.tensor(dvhs["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64),
            torch.tensor(dvhs["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64),
            torch.tensor(dvhs["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64),
        )
        assert 0.0 < float(ch[0]) < 1.0

        # Batched 1D [B] parameter parity against per-row scalar calls & Tier B strata.
        b_sz = 3
        d3 = d.repeat(b_sz, 1)
        t3 = t.repeat(b_sz, 1)
        dr3 = dr.repeat(b_sz, 1)
        td50_v = torch.tensor([60.0, 66.5, 72.0], dtype=torch.float64)
        m_v = torch.tensor([0.15, 0.175, 0.22], dtype=torch.float64)
        n_v = torch.tensor([0.05, 0.12, 0.45], dtype=torch.float64)
        rho_v = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
        th_v = torch.tensor([1.5, 2.5, 3.5], dtype=torch.float64)
        lkb_b, geud_b = eval_lkb_ntcp_cuda(d3, t3, dr3, s_b, v_b, td50_v, m_v, n_v, rho_v, th_v)
        for i in range(b_sz):
            n_i, g_i = eval_lkb_ntcp_cuda(
                d, t, dr, s_b, v_b,
                float(td50_v[i]), float(m_v[i]), float(n_v[i]), float(rho_v[i]), float(th_v[i]),
            )
            assert math.isclose(float(lkb_b[i]), float(n_i[0]), abs_tol=1e-12)
            assert math.isclose(float(geud_b[i]), float(g_i[0]), abs_tol=1e-12)

        s1 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64)
        v1 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64)
        s2 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64)
        v2 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64)
        b0_v = torch.tensor([-6.09, -5.80, -6.30], dtype=torch.float64)
        b1_v = torch.tensor([0.057, 0.050, 0.065], dtype=torch.float64)
        b2_v = torch.tensor([0.037, 0.042, 0.031], dtype=torch.float64)
        ch_b = eval_christianen_logistic_cuda(
            d3, s1, v1, s2, v2, intercept=b0_v, beta_spcm=b1_v, beta_sgl=b2_v
        )
        bm_v = torch.tensor([0.0688, 0.061, 0.075], dtype=torch.float64)
        bc_v = torch.tensor([1.50, 1.35, 1.65], dtype=torch.float64)
        hu_b = eval_huang_logistic_cuda(
            d3, s_es, v_es, intercept=b0_v, beta_med=bm_v, beta_chemo=bc_v
        )
        for i in range(b_sz):
            ch_i = eval_christianen_logistic_cuda(
                d, s1, v1, s2, v2,
                intercept=float(b0_v[i]), beta_spcm=float(b1_v[i]), beta_sgl=float(b2_v[i]),
            )
            hu_i = eval_huang_logistic_cuda(
                d, s_es, v_es,
                intercept=float(b0_v[i]), beta_med=float(bm_v[i]), beta_chemo=float(bc_v[i]),
            )
            assert math.isclose(float(ch_b[i]), float(ch_i[0]), abs_tol=1e-12)
            assert math.isclose(float(hu_b[i]), float(hu_i[0]), abs_tol=1e-12)

        assert set(load_tier_b_dvhs("High_Sparing").keys()) == set(dvhs.keys())
        assert set(load_tier_b_dvhs("Low_Sparing").keys()) == set(dvhs.keys())
        with pytest.raises(ValueError, match="Unsupported Tier B stratum"):
            load_tier_b_dvhs("Invalid_Sparing")
        return

    raise ValueError(f"Unknown case_name: {case_name}")


if __name__ == "__main__":
    _run_isolated_case(sys.argv[1])
