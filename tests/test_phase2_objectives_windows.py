"""Unit tests for Phase 2 Step 2 six-config objectives, W_95/5, H2b, and batched ODE kinetics.

Executed in isolated subprocesses so PyTorch/CUDA DLLs do not inflate shared pytest RSS.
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
            f"Isolated Step 2 test {case_name!r} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_six_configs_constraints_and_non_pooling() -> None:
    """Verify all 6 configs, zero esophagus double-counting, Prostate V50, and GBM Dmax."""
    _invoke_isolated("six_configs")


def test_w95_5_gate5_parity_and_huang_baseline() -> None:
    """Verify W_95/5 matches Gate 5 baselines and Huang zero-dose > 5% flags unattainable."""
    _invoke_isolated("w95_5")


def test_h2b_gate3_parity_and_singularity() -> None:
    """Verify H2b 3x3 root parity, Delta_Q sign, and distinct-schedule singularity branch."""
    _invoke_isolated("h2b")


def test_arm_ab_operating_points_and_batched_kinetics() -> None:
    """Verify Arm A/B clipping rule and BatchedSiteKinetics [B] ODE parity."""
    _invoke_isolated("arm_ab_and_batched")


def test_1b_w95_5_uses_christianen_not_huang() -> None:
    """Verify 1B_HNSCC_Hybrid W_95/5 dispatches Christianen dysphagia, not Huang."""
    _invoke_isolated("w95_5_1b_christianen")


def test_1a_requires_custom_dvhs_by_default() -> None:
    """Verify 1A/1B HNSCC raise ValueError without custom_dvhs unless smoke flag is set."""
    _invoke_isolated("hnscc_requires_custom_dvhs")


def _run_isolated(case_name: str) -> None:
    import importlib.util
    import math
    from typing import Any

    import numpy as np
    import torch

    from rfie.config import MANIFEST_DIR, PREREG_LOCK_DIR
    from rfie.physics import (
        BatchedSiteKinetics,
        evaluate_config_cuda,
        load_site_kinetics_dict,
        make_mon_fri_schedule_tensors,
        simulate_tumor_ode_cuda,
        solve_dual_n0_operating_points,
        solve_h2b_projection_cuda,
        solve_w95_5_window_cuda,
        verify_h2b_distinct_singularity_cuda,
    )

    def _load_prereg() -> Any:
        spec = importlib.util.spec_from_file_location(
            "verify_rfie_v3_4_9a", PREREG_LOCK_DIR / "verify_rfie_v3_4_9a.py"
        )
        assert spec is not None and spec.loader is not None
        mod: Any = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.MANIFEST_DIR = MANIFEST_DIR
        return mod

    if case_name == "six_configs":
        d_ref, gaps, dr_ref = make_mon_fri_schedule_tensors(35)
        t_ref = torch.zeros_like(d_ref)
        t_ref[1:] = torch.cumsum(d_ref[:-1] / dr_ref[:-1] + gaps, dim=0)
        d2 = torch.stack((d_ref, 3.0 * d_ref), dim=0)
        t2 = torch.stack((t_ref, t_ref), dim=0)
        dr2 = torch.stack((dr_ref, dr_ref), dim=0)

        for cid in (
            "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
            "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
        ):
            res = evaluate_config_cuda(
                cid, d2, t2, dr2, allow_synthetic_hnscc_smoke=cid.startswith("1")
            )
            assert res.config_id == cid
            assert "esophagus_acute_rt_alone_belderbos2005" not in res.ntcp_by_organ or (
                "esophagus_acute_crt_huang2012" not in res.ntcp_by_organ
            )
            if cid == "1B_HNSCC_Hybrid":
                assert res.dysphagia_eqd2_ntcp is not None
                assert res.dysphagia_eqd2_extrapolative is True
            if cid == "3_PROSTATE":
                assert "femoral_head_v50_eqd2" in res.secondary_metrics
                assert "spinal_cord" not in res.ntcp_by_organ
                assert "brainstem" not in res.ntcp_by_organ
            if cid == "4_GBM":
                assert "optic_pathway_dmax_eqd2_gy" in res.secondary_metrics
                assert not bool(res.is_feasible[1])
                assert "GBM_OPTIC_DMAX_GT_55GY" in res.rejection_reasons[1]

        # 2B Low_Sparing baseline (65.50% > 55%) emits NO_FEASIBLE_CANDIDATE_FOUND cleanly.
        res_low = evaluate_config_cuda(
            "2B_NSCLC_Huang_CRT", d2[:1], t2[:1], dr2[:1], stratum="Low_Sparing"
        )
        assert res_low.cohort_status == "NO_FEASIBLE_CANDIDATE_FOUND"
        assert res_low.rejection_reasons == ["NO_FEASIBLE_CANDIDATE_FOUND"]
        res_hi = evaluate_config_cuda(
            "2B_NSCLC_Huang_CRT", d2[:1], t2[:1], dr2[:1], stratum="High_Sparing"
        )
        assert res_hi.cohort_status == "OK" and bool(res_hi.is_feasible[0])
        return

    if case_name == "w95_5":
        expected = {
            ("3_PROSTATE", 39): 0.8594,
            ("2A_NSCLC_Belderbos_RT", 30): 0.5706,
            ("4_GBM", 30): 0.9205,
        }
        for (cid, nfx), exp_ratio in expected.items():
            d_r, gaps_r, dr_r = make_mon_fri_schedule_tensors(nfx)
            w_res = solve_w95_5_window_cuda(cid, d_r, gaps_r, dr_r, stratum="Moderate_Sparing")
            assert w_res.attainable and w_res.w95_5_ratio is not None
            assert math.isclose(w_res.w95_5_ratio, exp_ratio, abs_tol=2e-3)

        d30, g30, dr30 = make_mon_fri_schedule_tensors(30)
        w_h = solve_w95_5_window_cuda(
            "2B_NSCLC_Huang_CRT", d30, g30, dr30, stratum="Moderate_Sparing"
        )
        assert not w_h.attainable and w_h.w95_5_ratio is None
        assert "UNATTAINABLE_BASELINE_GT_5PCT" in w_h.status
        assert math.isclose(w_h.zero_dose_ntcp, 0.16383, abs_tol=1e-4)
        return

    if case_name == "h2b":
        prereg = _load_prereg()
        n10 = 10
        d_ref = torch.full((n10,), 2.0, dtype=torch.float64)
        dr10 = torch.full((n10,), 360.0, dtype=torch.float64)
        t4 = torch.arange(n10, dtype=torch.float64) * 4.0
        w_front = torch.tensor(
            [1.9, 1.7, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1], dtype=torch.float64
        )
        h_res = solve_h2b_projection_cuda(
            w_front, d_ref, t4, dr10, t_half_t_h=1.0, t_half_o_h=3.5
        )
        assert h_res.bed_residual_gy <= 1e-10
        assert h_res.flag == "VALID_CROSSOVER"
        assert math.isclose(
            h_res.delta_q_t_eff_gy2,
            prereg.q_eff_markov(
                (h_res.lambda_star * w_front).numpy(), t4.numpy(), dr10.numpy(), 1.0
            ) - prereg.q_eff_markov(d_ref.numpy(), t4.numpy(), dr10.numpy(), 1.0),
            abs_tol=1e-11,
        )

        sing = verify_h2b_distinct_singularity_cuda()
        assert sing.flag == "SINGULAR_DENOMINATOR_NO_CROSSOVER"
        assert math.isclose(sing.l2_distance_gy, 4.3922, abs_tol=1e-3)
        assert abs(sing.delta_q_t_eff_gy2) <= 1e-10
        assert math.isclose(sing.delta_q_tilde_o_eff_gy2, -13.6446, abs_tol=1e-3)
        return

    if case_name == "arm_ab_and_batched":
        d_r, gaps_r, dr_r = make_mon_fri_schedule_tensors(35)
        t_r = torch.zeros_like(d_r)
        t_r[1:] = torch.cumsum(d_r[:-1] / dr_r[:-1] + gaps_r, dim=0)
        kin = load_site_kinetics_dict()["HNSCC"]
        b_kin = BatchedSiteKinetics(
            base=kin,
            alpha_s=torch.tensor([kin.alpha_s, kin.alpha_s * 1.1, 0.60], dtype=torch.float64),
            rho_t_gy=torch.tensor([kin.rho_t_gy, 8.0, 12.0], dtype=torch.float64),
        )
        d3, t3, dr3 = d_r.repeat(3, 1), t_r.repeat(3, 1), dr_r.repeat(3, 1)
        res_b = simulate_tumor_ode_cuda(d3, t3, dr3, b_kin, dt_sub=0.25)
        for idx in range(3):
            k_i = BatchedSiteKinetics(
                base=kin,
                alpha_s=float(b_kin.alpha_s[idx]),  # type: ignore[index]
                rho_t_gy=float(b_kin.rho_t_gy[idx]),  # type: ignore[index]
            )
            res_i = simulate_tumor_ode_cuda(d_r, t_r, dr_r, k_i, dt_sub=0.25)
            assert math.isclose(float(res_b.tcp_eot[idx]), float(res_i.tcp_eot[0]), abs_tol=1e-12)

        ops = solve_dual_n0_operating_points("HNSCC", d3, t3, dr3, kinetics=b_kin)
        assert len(ops) == 6
        arm_a = [o for o in ops if o.arm == "Arm_A"]
        assert any(o.flag == "PRIOR_RANGE_CLIPPING_GT_5PCT" for o in arm_a)
        assert all(not bool(o.was_clipped.any()) for o in ops if o.arm == "Arm_B")
        n0_arr = arm_a[0].n0_values.numpy()
        np.testing.assert_allclose(n0_arr.clip(1e5, 1e10), n0_arr)
        return

    if case_name == "w95_5_1b_christianen":
        import pytest

        from rfie.physics import eval_christianen_logistic_cuda, load_tier_b_dvhs

        d35, g35, dr35 = make_mon_fri_schedule_tensors(35)
        w1b = solve_w95_5_window_cuda(
            "1B_HNSCC_Hybrid", d35, g35, dr35, allow_synthetic_hnscc_smoke=True
        )
        assert w1b.attainable and w1b.w95_5_ratio is not None
        dvhs = load_tier_b_dvhs("Moderate_Sparing")
        s1 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=torch.float64)
        v1 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=torch.float64)
        s2 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64)
        v2 = torch.tensor(dvhs["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64)
        z_zero = torch.zeros((1, 1), dtype=torch.float64)
        ch0 = float(eval_christianen_logistic_cuda(z_zero, s1, v1, s2, v2)[0])
        assert ch0 < 0.01  # Christianen zero-dose ~0.00226 (whereas Huang is 0.16383)
        assert w1b.zero_dose_ntcp < 0.01
        with pytest.raises(ValueError, match="custom_dvhs"):
            solve_w95_5_window_cuda("1B_HNSCC_Hybrid", d35, g35, dr35)
        return

    if case_name == "hnscc_requires_custom_dvhs":
        import pytest

        d35, g35, dr35 = make_mon_fri_schedule_tensors(35)
        t35 = torch.zeros_like(d35)
        t35[1:] = torch.cumsum(d35[:-1] / dr35[:-1] + g35, dim=0)
        for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
            with pytest.raises(ValueError, match="custom_dvhs"):
                evaluate_config_cuda(cid, d35, t35, dr35)
            partial = {"spinal_cord": (torch.full((20,), 0.3), torch.full((20,), 0.05))}
            with pytest.raises(ValueError, match="custom_dvhs"):
                evaluate_config_cuda(cid, d35, t35, dr35, custom_dvhs=partial)
        return

    raise ValueError(f"Unknown case_name: {case_name}")


if __name__ == "__main__":
    _run_isolated(sys.argv[1])
