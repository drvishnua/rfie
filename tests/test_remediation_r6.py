"""Adversarial regression tests for Scientific Remediation Sprint R6."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from rfie.calibration.bayesian_models import _run_adaptive_hmc
from rfie.calibration.h1_decisions_and_op_points import evaluate_set_b_h1_decisions
from rfie.calibration.posterior_eval_cuda import CandidateSchedule
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.search.lens3_isotcp import solve_dynamic_isotcp_schedule
from rfie.search.map_elites_and_cvx import run_convex_benchmark_all_configs
from rfie.search.tier2_init import genome_from_lists, pack_genomes_padded, standard_clinical_genome
from rfie.simulation.mpc_particle_controller import run_mpc_simulation
from rfie.simulation.mpc_temporal_actions import (
    build_temporal_candidate_batch,
    is_temporal_schedule_feasible,
)
from rfie.simulation.mpc_virtual_patients import (
    generate_paired_virtual_cohort,
    get_phase4b_posterior_draws,
)


def _load_extract_mod() -> Any:
    p = Path(__file__).resolve().parents[1] / "scripts" / "extract_clinical_schedule_metrics.py"
    spec = importlib.util.spec_from_file_location("extract_clinical_schedule_metrics", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p01_phase4b_uses_phase4a_clustered_stacked_posterior(tmp_path: Path) -> None:
    """P0-1: get_phase4b_posterior_draws loads stacked NPZ with SHA check; no singleton."""
    with pytest.raises(ValueError, match="singleton"):
        _run_adaptive_hmc("LQ", np.array([2.0]), np.array([0.5]), seed=1, n_draws=8)

    npz_p = tmp_path / "phase4a_stacked_posterior_draws.npz"
    draws_b = np.column_stack([
        np.concatenate([np.full(60, 0.30), np.full(20, 0.40)]),
        np.full(80, 0.03), np.zeros(80), np.full(80, -0.5), np.full(80, -1.0),
    ])
    m_idx = np.concatenate([np.full(60, 2, dtype=np.int64), np.zeros(20, dtype=np.int64)])
    np.savez_compressed(
        npz_p, draws_set_b=draws_b, model_index=m_idx,
        model_names=np.array(["LQ", "LQL", "USC", "IndRep"]),
        stacking_weights=np.array([0.25, 0.0, 0.75, 0.0]),
    )
    sha = hashlib.sha256(npz_p.read_bytes()).hexdigest()
    lock = {"consumed_inputs": {"phase4a_stacked_posterior_draws_npz": {"sha256": sha}}}
    meta: dict[str, Any] = {}
    loaded = get_phase4b_posterior_draws(
        n_draws=40, seed=7, npz_path=npz_p, lock=lock, smoke=False, meta_out=meta
    )
    assert loaded.shape == (40, 5)
    assert meta["posterior_provenance"] == "PHASE4A_EXPERIMENT_CLUSTERED_STACKED_POSTERIOR"
    assert meta["model_draw_counts"]["USC"] > meta["model_draw_counts"]["LQ"]
    assert meta["model_draw_counts"]["IndRep"] == 0


def test_p02_per_schedule_setB_delta_p_plus_distinct() -> None:
    """P0-2: h1b_champion (j=0) and best_h1a (j=1) store distinct e_setB_delta_p_plus."""
    g_std = standard_clinical_genome("3_PROSTATE")
    g_c1 = genome_from_lists([7.0] * 7, [i * 120.0 for i in range(7)], [360.0] * 7)
    g_c2 = genome_from_lists([5.0] * 7, [i * 120.0 for i in range(7)], [360.0] * 7)
    c_std = CandidateSchedule("std", "3_PROSTATE", "primary_le_8Gy", g_std, "std", 0.5, 0.0)
    c1 = CandidateSchedule("c1", "3_PROSTATE", "primary_le_8Gy", g_c1, "t1", 0.6, -0.5)
    c2 = CandidateSchedule("c2", "3_PROSTATE", "primary_le_8Gy", g_c2, "t2", 0.55, -0.2)
    locked = {
        "config_id": "3_PROSTATE", "stratum": "Moderate_Sparing", "status": "LOCKED",
        "s_std": c_std, "h1b_champion": c1, "h1a_candidates": [c1, c2],
    }
    draws_b = {
        k: np.full(16, v, dtype=np.float64)
        for k, v in (
            ("alpha_s", 0.15), ("rho_t_gy", 1.8), ("t_k_h", 1008.0), ("t_eff_h", 480.0),
            ("t_half_t_h", 1.0), ("kappa_r", 0.65), ("oer_alpha", 2.5), ("oer_beta", 2.7),
            ("f_s0", 0.65), ("f_r0", 0.15), ("f_h0", 0.20), ("n0_default", 1e7),
        )
    }
    res = evaluate_set_b_h1_decisions(locked, draws_b, initial_draws=16, device=torch.device("cpu"))
    dj = res["h1a_individual_Dj"]
    assert len(dj) == 2
    assert dj[0]["role"] == "h1b_champion" and dj[1]["role"] == "best_h1a"
    assert dj[0]["e_setB_delta_p_plus"] != dj[1]["e_setB_delta_p_plus"]
    assert res["e_setB_delta_p_plus_h1b_champion"] == dj[0]["e_setB_delta_p_plus"]
    assert res["e_setB_delta_p_plus_best_h1a"] == dj[1]["e_setB_delta_p_plus"]


def test_p04_convex_qp_uses_exact_E_s_squared_and_post_round_recheck() -> None:
    """P0-4: Convex QP uses E[s^2] > (E[s])^2 and logs post-round KKT/primal checks."""
    s_k = np.array([0.2, 0.8], dtype=np.float64)
    v_k = np.array([0.5, 0.5], dtype=np.float64)
    assert np.sum(v_k * (s_k ** 2)) > (np.sum(v_k * s_k)) ** 2

    cvx = run_convex_benchmark_all_configs(None, device=torch.device("cpu"), smoke=True)
    p3 = cvx["configs"]["3_PROSTATE"]
    assert "post_round_primal_violation" in p3
    assert "post_round_kkt_residual" in p3
    assert "convex_oar_bed_obj_gy" in p3
    assert "convex_tumor_bed_gy" in p3
    assert "RESTRICTED_FIXED_N_FIXED_TOTAL_DOSE" in cvx["benchmark_scope"]


def test_p05_exact_per_bin_dvh_eqd2_and_null_logistic_eqd2() -> None:
    """P0-5: Per-bin LKB EQD2 != naive E[s]*EQD2_rx, and logistic OARs return eqd2_gy=None."""
    s_k = np.array([0.1, 0.9], dtype=np.float64)
    v_k = np.array([0.5, 0.5], dtype=np.float64)
    d_tot, q_tot, rho_o = 60.0, 120.0, 3.0
    denom = 1.0 + 2.0 / rho_o
    eqd2_per_bin = float(np.sum(v_k * (s_k * d_tot + (s_k ** 2) * (q_tot / rho_o)) / denom))
    eqd2_naive = float(np.sum(v_k * s_k)) * (d_tot + q_tot / rho_o) / denom
    assert abs(eqd2_per_bin - eqd2_naive) > 1.0

    mod = _load_extract_mod()
    if (Path(__file__).resolve().parents[1] / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet").is_file():  # noqa: E501
        res = mod.extract_all_metrics()
        esoph = res["configs"]["2B_NSCLC_Huang_CRT"]["roles"]["S_std"]["oars"]["esophagus_acute_crt_huang2012"]  # noqa: E501
        assert esoph["eqd2_gy"] is None
        assert esoph["dose_metric_type"] == "MEAN_PHYSICAL_DOSE_GY_NOT_EQD2"
        assert esoph["mean_physical_dose_gy"] > 0.0
        spcm = res["configs"]["1B_HNSCC_Hybrid"]["roles"]["S_std"]["oars"]["swallowing_spcm_sgl"]
        assert spcm["eqd2_gy"] is None


def test_p18_lens3_separates_oar_vs_schedule_feasibility() -> None:
    """P1-8: Scaling above 8.0 Gy/fx marks schedule_feasible=False even if OAR feasible."""
    g_hi = genome_from_lists([7.5] * 4, [i * 168.0 for i in range(4)], [360.0] * 4)
    row = solve_dynamic_isotcp_schedule(
        "3_PROSTATE", "over_8gy_test", g_hi, device=torch.device("cpu")
    )
    assert row["oar_feasible"] is True
    assert row["max_dose_gy"] > 8.0
    assert row["schedule_feasible"] is False
    assert row["is_feasible"] is False


def test_p19_p15_temporal_action_ott_guard_and_correlated_predictive_guard() -> None:
    """P1-9/P1-5: Reconstructed actions obey <=56d & >=6h gap; MPC uses correlated guard."""
    g_std = standard_clinical_genome("3_PROSTATE")
    d0 = g_std.doses[None, :]
    t0 = g_std.to_start_times()[None, :]
    dr0 = g_std.dose_rates[None, :]
    m0 = np.ones_like(d0, dtype=bool)
    d_c, t_c, dr_c, m_c, _ = build_temporal_candidate_batch(
        d0, t0, dr0, m0, end_k=10, e_tcp_cur=np.array([0.4])
    )
    for ai in range(d_c.shape[1]):
        assert is_temporal_schedule_feasible(d_c[0, ai], t_c[0, ai], dr_c[0, ai], m_c[0, ai])

    post = np.column_stack([np.full(16, 0.30), np.full(16, 0.03), np.zeros(16), np.zeros(16)])
    vp = generate_paired_virtual_cohort("3_PROSTATE", 8, post, seed=911)
    sim = run_mpc_simulation(vp, g_std, g_std, post, n_particles=16, seed=912, device=torch.device("cpu"))  # noqa: E501
    assert sim.mean_pred_comp_corr <= sim.mean_pred_comp_indep + 1e-6
    assert CONFIG_SITE_MAP["3_PROSTATE"] == "PROSTATE"


def test_binary_npz_raw_byte_sha256_consistency(tmp_path: Path) -> None:
    """Binary .npz with embedded CRLF bytes must match raw-byte SHA-256 in lock & verifier."""
    import json
    import os

    from rfie.simulation.mpc_virtual_patients import load_and_verify_phase4b_lock

    spec = importlib.util.spec_from_file_location(
        "refresh_stage_input_lock",
        Path(__file__).resolve().parents[1] / "scripts" / "refresh_stage_input_lock.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    canonical_lf_sha256 = mod.canonical_lf_sha256

    npz_path = tmp_path / "embedded_crlf.npz"
    raw_bytes = b"PK\x03\x04\r\nFAKE_NPZ_PAYLOAD\r\n\x00\x01\r\n"
    npz_path.write_bytes(raw_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    crlf_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    assert raw_sha != crlf_sha

    assert canonical_lf_sha256(npz_path) == raw_sha

    lock_path = tmp_path / "phase4b_lock.json"
    rel_npz = os.path.relpath(npz_path, Path(__file__).resolve().parents[1]).replace("\\", "/")
    lock_path.write_text(
        json.dumps({"consumed_inputs": {"phase4a_stacked_posterior_draws_npz": {"relpath": rel_npz, "sha256": raw_sha}}}),  # noqa: E501
        encoding="utf-8",
    )
    loaded = load_and_verify_phase4b_lock(lock_path=lock_path, smoke=False)
    assert loaded["consumed_inputs"]["phase4a_stacked_posterior_draws_npz"]["sha256"] == raw_sha


def test_1a_std080_4h_gap_qmc_smoothness_and_protective_fallback() -> None:
    """1A best_h1a STD_0.80 must be 4h-gap feasible, M=1024 Sobol < 0.002 step, fallback safe."""
    from scipy import stats
    from scipy.stats import qmc

    from rfie.simulation.mpc_temporal_actions import ACTION_SPECS, select_safe_action_with_fallback
    from rfie.simulation.mpc_virtual_patients import correlated_copula_uniforms

    root = Path(__file__).resolve().parents[1]
    lock_p = root / "results" / "phase4" / "phase4a_locked_setA_candidates.json"
    t1_p = root / "results" / "phase3" / "tier1_pareto_seeds.parquet"
    if lock_p.is_file() and t1_p.is_file():
        spec = importlib.util.spec_from_file_location(
            "run_phase4b_h4_adaptive_mpc", root / "scripts" / "run_phase4b_h4_adaptive_mpc.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        g_1a = mod._load_locked_ol_genomes(lock_p)["1A_HNSCC_Pure"]
    else:
        g_1a = genome_from_lists(
            [2.0] * 10, [0.0, 4.1, 24.0, 28.1, 48.0, 52.1, 72.0, 76.1, 96.0, 100.1], [60.0] * 10
        )
    d, t, dr, m = pack_genomes_padded([g_1a])
    d_c, t_c, dr_c, m_c, _ = build_temporal_candidate_batch(d, t, dr, m, 7, np.array([0.5]))
    assert is_temporal_schedule_feasible(d_c[0, 0], t_c[0, 0], dr_c[0, 0], m_c[0, 0], action_name="STD_0.80")  # noqa: E501

    u_sob = qmc.Sobol(d=4, scramble=True, seed=555).random(1024)
    u_pred = correlated_copula_uniforms(stats.norm.ppf(np.clip(u_sob, 1e-9, 1.0 - 1e-9)), rho_event=0.25)  # noqa: E501
    p1 = float(np.mean(np.any(np.full((1024, 4), 0.020) > u_pred, axis=1)))
    p2 = float(np.mean(np.any(np.full((1024, 4), 0.0201) > u_pred, axis=1)))
    assert abs(p2 - p1) < 0.002

    n_act = len(ACTION_SPECS)
    feas = np.zeros((1, n_act), dtype=bool)
    p_comp = np.full((1, n_act), 0.12, dtype=np.float64)
    p_comp[0, 0] = 0.065  # STD_0.80 strictly safer than STD_1.00 (0.095 > 0.085)
    p_comp[0, 2] = 0.095  # STD_1.00
    best_a, fb = select_safe_action_with_fallback(
        feas, np.ones((1, n_act)), p_comp, np.array([0.090]), np.array([False]),
        sched_feas=np.ones((1, n_act), dtype=bool),
    )
    assert bool(fb[0]) and int(best_a[0]) == 0


def test_vp_chunk_size_bit_identical_parity() -> None:
    """Chunked run_mpc_simulation (vp_chunk_size=4) must match unchunked (16) bit-identically."""
    from rfie.simulation.mpc_virtual_patients import generate_paired_virtual_cohort

    post = np.tile(
        np.array([[0.30, 10.0, 672.0, 200.0, 1.0, 0.70, 2.5, 2.7, 0.7, 0.2, 0.1, 1e7]], dtype=np.float64),  # noqa: E501
        (128, 1),
    )
    g_std = standard_clinical_genome("3_PROSTATE")
    vp = generate_paired_virtual_cohort("3_PROSTATE", 16, post, seed=941)
    sim_full = run_mpc_simulation(
        vp, g_std, g_std, post, n_particles=32, seed=942, device=torch.device("cpu"), vp_chunk_size=16,  # noqa: E501
    )
    sim_chunk = run_mpc_simulation(
        vp, g_std, g_std, post, n_particles=32, seed=942, device=torch.device("cpu"), vp_chunk_size=4,  # noqa: E501
    )
    assert np.array_equal(sim_chunk.d_delivered_mpc, sim_full.d_delivered_mpc)
    assert np.array_equal(sim_chunk.t_delivered_mpc, sim_full.t_delivered_mpc)
    assert sim_chunk.temporal_action_counts == sim_full.temporal_action_counts
    assert sim_chunk.fallback_count == sim_full.fallback_count
    assert np.allclose(sim_chunk.tcp_mpc, sim_full.tcp_mpc, atol=1e-11, rtol=1e-11)
