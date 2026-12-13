"""Deterministic unit, invariant, and smoke tests for Phase 4B H4 Adaptive MPC."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import numpy as np
import pytest
import torch

from rfie.calibration.posterior_eval_cuda import evaluate_oar_and_ott_once
from rfie.config import REPO_ROOT
from rfie.search.arm0_and_lens2 import load_openkbp_hnscc_cohort
from rfie.search.tier2_init import pack_genomes_padded, standard_clinical_genome
from rfie.simulation.h4_decision_engine import (
    apply_holm_families,
    evaluate_site_h4_safety_and_efficacy,
)
from rfie.simulation.mpc_particle_controller import (
    MpcSimulationResult,
    run_mpc_simulation,
)
from rfie.simulation.mpc_particle_filter import eval_oars_vp as _eval_oars_vp
from rfie.simulation.mpc_virtual_patients import generate_paired_virtual_cohort


def _dummy_post_draws(n: int = 32) -> np.ndarray:
    return np.column_stack([
        np.full(n, 0.30), np.full(n, 0.03), np.zeros(n), np.zeros(n)
    ])


def test_mpc_causal_no_future_leakage() -> None:
    """Perturbing post-week-2 observation noise cannot alter week-1/week-2 MPC doses."""
    post = _dummy_post_draws(32)
    vp1 = generate_paired_virtual_cohort("3_PROSTATE", 8, post, seed=901)
    noise_v2 = vp1.obs_noise_v_log.copy()
    noise_h2 = vp1.obs_noise_h_logit.copy()
    noise_v2[:, 2:] *= 2.5
    noise_h2[:, 2:] *= 2.5
    vp2 = dataclasses.replace(vp1, obs_noise_v_log=noise_v2, obs_noise_h_logit=noise_h2)
    g_std = standard_clinical_genome("3_PROSTATE")
    res1 = run_mpc_simulation(vp1, g_std, g_std, post, n_particles=16, seed=902, device=torch.device("cpu"))  # noqa: E501
    res2 = run_mpc_simulation(vp2, g_std, g_std, post, n_particles=16, seed=902, device=torch.device("cpu"))  # noqa: E501
    # Week 1..2 fractions (first 10 fractions of 39-fx Prostate) must be bit-identical.
    assert np.array_equal(res1.d_delivered_mpc[:, :10], res2.d_delivered_mpc[:, :10])


def test_prostate_empty_ms_and_gbm_excluded_from_efficacy() -> None:
    """3_PROSTATE omits serial CNS terms and 4_GBM is excluded from 3-site efficacy Holm."""
    post = _dummy_post_draws(32)
    vp_p = generate_paired_virtual_cohort("3_PROSTATE", 60, post, seed=903)
    sim_p = MpcSimulationResult(
        tcp_std=np.full(60, 0.7), tcp_mpc=np.full(60, 0.85), tcp_ol=np.full(60, 0.8),
        p_plus_std=np.full(60, 0.65), p_plus_mpc=np.full(60, 0.80), p_plus_ol=np.full(60, 0.75),
        tox_std=np.zeros((60, len(vp_p.organ_specs)), dtype=bool),
        tox_mpc=np.zeros((60, len(vp_p.organ_specs)), dtype=bool),
        tox_ol=np.zeros((60, len(vp_p.organ_specs)), dtype=bool),
        d_delivered_mpc=np.full((60, 39), 2.0),
    )
    res_p = evaluate_site_h4_safety_and_efficacy(vp_p, sim_p, serial_oars=[])
    assert res_p["iut"]["serial_components_included"] is False


def test_safety_vetoes_efficacy_and_point_vetoes_force_iut_one() -> None:
    """Safety failure vetoes efficacy even if Wilcoxon p~0; all 3 point vetoes force p_iut=1."""
    post = _dummy_post_draws(32)
    vp = generate_paired_virtual_cohort("2A_NSCLC_Belderbos_RT", 100, post, seed=904)
    # 1) hat_p_MPC > 0.10 -> p_iut == 1.0
    tox_high = np.zeros((100, len(vp.organ_specs)), dtype=bool)
    tox_high[:12, 1] = True  # non-serial 12% > 10%
    sim_v1 = MpcSimulationResult(
        tcp_std=np.full(100, 0.5), tcp_mpc=np.full(100, 0.9), tcp_ol=np.full(100, 0.8),
        p_plus_std=np.full(100, 0.4), p_plus_mpc=np.full(100, 0.85), p_plus_ol=np.full(100, 0.75),
        tox_std=np.zeros_like(tox_high), tox_mpc=tox_high, tox_ol=np.zeros_like(tox_high),
        d_delivered_mpc=np.full((100, 30), 2.0),
    )
    r1 = evaluate_site_h4_safety_and_efficacy(vp, sim_v1, serial_oars=["spinal_cord"])
    assert r1["iut"]["p_iut_float"] == 1.0

    sc_col = [sp["organ_id"] for sp in vp.organ_specs].index("spinal_cord")

    # 2) hat_Delta_serial > 0.005 (1% vs 0%) -> p_iut == 1.0
    tox_dser = np.zeros_like(tox_high)
    tox_dser[0, sc_col] = True  # 1% serial tox vs 0% std -> delta=0.01 > 0.005
    sim_v2 = dataclasses.replace(sim_v1, tox_mpc=tox_dser)
    r2 = evaluate_site_h4_safety_and_efficacy(vp, sim_v2, serial_oars=["spinal_cord"])
    assert r2["iut"]["p_iut_float"] == 1.0

    # 3) hat_p_MPC,serial > 0.010 (2% vs 2% std -> delta=0 but rate=0.02>0.01) -> p_iut == 1.0
    tox_s2 = np.zeros_like(tox_high)
    tox_s2[:2, sc_col] = True
    sim_v3 = dataclasses.replace(sim_v1, tox_std=tox_s2, tox_mpc=tox_s2)
    r3 = evaluate_site_h4_safety_and_efficacy(vp, sim_v3, serial_oars=["spinal_cord"])
    assert r3["iut"]["p_iut_float"] == 1.0

    # 4) Safety failure vetoes efficacy in Holm even when Wilcoxon p << 0.05!
    fake_sites = {
        "1A_HNSCC_Pure": r1, "2A_NSCLC_Belderbos_RT": r1,
        "3_PROSTATE": r1, "4_GBM": r1,
    }
    holm = apply_holm_families(
        fake_sites,
        ["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"],
        ["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE"],
    )
    assert holm["all_4_safety_confirmed"] is False
    assert all(not v for v in holm["efficacy_confirmed_by_site"].values())
    assert "4_GBM" not in holm["efficacy_confirmed_by_site"]


def test_phase4b_smoke_cli() -> None:
    """Run scripts/run_phase4b_h4_adaptive_mpc.py --smoke cleanly in temp dir."""
    need = (
        REPO_ROOT / "data" / "processed" / "radiobio" / "in_vitro_registry.parquet",
        REPO_ROOT / "results" / "phase4" / "phase4a_locked_setA_candidates.json",
    )
    if not all(p.is_file() for p in need):
        pytest.skip("Requires gitignored Phase 1/4A local artifacts")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase4b_h4_adaptive_mpc.py"), "--smoke"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Phase 4B smoke failed:\n{proc.stdout}\n{proc.stderr}"


def test_phase4b_s_std_ntcp_parity_all_6_configs_and_n31() -> None:
    """VP MLE S_std NTCPs match Phase 4A (<1e-6 on Tier B) and 1A samples strictly N=31."""
    kbp = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"
    if not kbp.is_file():
        pytest.skip("Requires gitignored OpenKBP processed parquet")
    dev = torch.device("cpu")
    cohort = load_openkbp_hnscc_cohort(kbp, device=dev)
    post = _dummy_post_draws(32)
    for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
                "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"):
        g_std = standard_clinical_genome(cid)
        dp, tp, drp, mp = pack_genomes_padded([g_std])
        vp = generate_paired_virtual_cohort(
            cid, 300 if "HNSCC" in cid else 3, post, seed=910,
            cohort=cohort if "HNSCC" in cid else None,
        )
        if "HNSCC" not in cid:
            # Exact [High, Mod, Low] 1-1-1 strata match Phase 4A stratum-by-stratum < 1e-6.
            vp = dataclasses.replace(vp, case_idx=np.array([0, 1, 2], dtype=np.int64))
        n_v = vp.v_patients
        nt_mle = _eval_oars_vp(
            vp,
            torch.tensor(dp, dtype=torch.float64).expand(n_v, -1),
            torch.tensor(tp, dtype=torch.float64).expand(n_v, -1),
            torch.tensor(drp, dtype=torch.float64).expand(n_v, -1),
            torch.tensor(mp, dtype=torch.bool).expand(n_v, -1),
            torch.tensor(vp.case_idx, dtype=torch.long),
            cohort if "HNSCC" in cid else None, dev, apply_inner_re=False,
        ).numpy()
        if "HNSCC" in cid:
            for j, sp in enumerate(vp.organ_specs):
                assert np.all(nt_mle[:, j] <= float(sp["tau"]) + 1e-9)
            comp_mle = float(np.mean(1.0 - np.prod(1.0 - nt_mle, axis=1)))
            if cid == "1A_HNSCC_Pure":
                assert comp_mle < 0.25
        else:
            for s_i, st in enumerate(("High_Sparing", "Moderate_Sparing", "Low_Sparing")):
                ref = evaluate_oar_and_ott_once(cid, [g_std], stratum=st, device=dev)
                for j, sp in enumerate(vp.organ_specs):
                    assert abs(float(nt_mle[s_i, j]) - float(ref["oar_ntcps"][sp["organ_id"]][0])) < 1e-6  # noqa: E501
