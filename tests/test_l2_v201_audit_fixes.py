"""Behavioural forensic remediation tests for Level 2 v2.0.1 (C-01, M-01..M-08, m-01..m-06)."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
import torch

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_exhaustive_generator import build_exhaustive_catalog
from rfie.level2.l2_mpc_guards import (
    audit_top_k_lookahead_truncation,
    compute_anatomy_clustered_inference,
    select_safe_action_l2_with_edic,
)
from rfie.physics.cell_cycle_extension import _run_3comp_raw, simulate_cell_cycle_sync
from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda, load_ntcp_registry_specs
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.simulation.stratified_vp import stratified_maxsafe_tango_logp_and_p

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from l2_rtdose_geometry import load_validated_rtdose, sample_rtdose_patient_points
from run_l2_phase4a_calibration import _assert_zero_group_overlap, _build_paper_cluster_ids


def test_c01_edic_fallback_never_silently_bypasses() -> None:
    """C-01: When ALL actions fail ed_ok but pass sched_feas, breach or halt is MANDATORY."""
    n_act = 12
    feas = np.zeros((2, n_act), dtype=bool)
    e_tcp = np.full((2, n_act), 0.5, dtype=np.float64)
    p_cp = np.full((2, n_act), 0.02, dtype=np.float64)
    comp_std = np.full(2, 0.05, dtype=np.float64)
    early_ok = np.array([False, True])
    sched_feas = np.ones((2, n_act), dtype=bool)
    ed_ok = np.zeros((2, n_act), dtype=bool)  # Forced total EDIC failure!
    oar_ok = np.ones((2, n_act), dtype=bool)
    comp_ok = np.ones((2, n_act), dtype=bool)

    tel: dict[str, int] = {}
    best_a, fb = select_safe_action_l2_with_edic(
        feas, e_tcp, p_cp, comp_std, early_ok,
        sched_feas=sched_feas, ed_ok=ed_ok, oar_ok=oar_ok, comp_ok=comp_ok, telemetry_out=tel,
    )
    assert bool(np.all(fb))
    assert int(best_a[0]) == n_act - 1 and int(best_a[1]) == n_act - 1
    assert tel["n_all_fail_edic_guard"] == 2
    assert tel["edic_no_safe_halt_count"] == 2
    assert tel["edic_residual_breach_count"] == 2
    assert tel["residual_guard_breach_count"] == 2


def _make_fake_rtdose(
    *,
    units: str = "GY",
    scaling: float | None = 0.01,
    for_uid: str = "1.2.3.4",
    iop: list[float] | None = None,
    ipp: list[float] | None = None,
    gfov: list[float] | None = None,
    arr: np.ndarray | None = None,
) -> SimpleNamespace:
    data = arr if arr is not None else np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    ns = SimpleNamespace(
        DoseUnits=units,
        FrameOfReferenceUID=for_uid,
        ImagePositionPatient=ipp if ipp is not None else [10.0, 20.0, 100.0],
        PixelSpacing=[2.0, 3.0],
        ImageOrientationPatient=iop if iop is not None else [1, 0, 0, 0, 1, 0],
        GridFrameOffsetVector=gfov if gfov is not None else [0.0, 5.0],
        pixel_array=(data / (scaling or 1.0)).astype(np.float64),
    )
    if scaling is not None:
        ns.DoseGridScaling = scaling
    return ns


def test_m01_rtdose_dicom_geometry_validation() -> None:
    """M-01: Relative/absolute GFOV, reversed slices, IOP, bad units, scaling, FoR, & OOG."""
    # Relative GFOV & shifted origin
    vd, err = load_validated_rtdose(_make_fake_rtdose(gfov=[0.0, 5.0]), expected_frame_of_ref_uid="1.2.3.4")  # noqa: E501
    assert err is None and vd is not None and vd.gfov_mode == "RELATIVE_OFFSET"
    d_in, oog = sample_rtdose_patient_points(vd, np.array([[10.0, 20.0, 100.0], [13.0, 22.0, 105.0]]))  # noqa: E501
    assert oog == 0.0 and len(d_in) == 2

    # Out-of-grid detection
    _, oog_out = sample_rtdose_patient_points(vd, np.array([[999.0, 999.0, 999.0]]))
    assert oog_out == 1.0

    # Legacy absolute-z GFOV
    vd_abs, err_abs = load_validated_rtdose(_make_fake_rtdose(ipp=[10.0, 20.0, 100.0], gfov=[100.0, 105.0]), expected_frame_of_ref_uid="1.2.3.4")  # noqa: E501
    assert err_abs is None and vd_abs is not None and vd_abs.gfov_mode == "LEGACY_ABSOLUTE_Z"

    # Reversed slice order
    vd_rev, err_rev = load_validated_rtdose(_make_fake_rtdose(gfov=[0.0, -5.0]), expected_frame_of_ref_uid="1.2.3.4")  # noqa: E501
    assert err_rev is None and vd_rev is not None and vd_rev.reversed_slices is True

    # Non-identity orthogonal IOP (90 deg rotation in XY)
    vd_rot, err_rot = load_validated_rtdose(_make_fake_rtdose(iop=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]), expected_frame_of_ref_uid="1.2.3.4")  # noqa: E501
    assert err_rot is None and vd_rot is not None
    v_rot, oog_rot = sample_rtdose_patient_points(vd_rot, np.array([[10.0, 23.0, 100.0]]))
    assert oog_rot == 0.0 and np.isclose(v_rot[0], 1.0, atol=1e-6)

    # Hard rejections
    assert load_validated_rtdose(_make_fake_rtdose(units="CGY"), expected_frame_of_ref_uid="1.2.3.4")[1] == "invalid_dose_units_CGY"  # noqa: E501
    assert load_validated_rtdose(_make_fake_rtdose(scaling=None), expected_frame_of_ref_uid="1.2.3.4")[1] == "missing_dose_grid_scaling"  # noqa: E501
    assert load_validated_rtdose(_make_fake_rtdose(for_uid="9.9.9"), expected_frame_of_ref_uid="1.2.3.4")[1] == "frame_of_reference_uid_mismatch"  # noqa: E501


def test_m02_m03_paper_cluster_cv_and_clarifi_year_split() -> None:
    """M-02/M-03: Connected-components paper clustering guarantees zero DOI & exp overlap."""
    dois = np.array(["10.1/a", "10.1/a", "10.1/b", "10.1/c", "10.1/b"])
    exps = np.array(["E1", "E2", "E3", "E3", "E4"])
    pc = _build_paper_cluster_ids(dois, exps)
    # 10.1/a rows share PC; 10.1/b and 10.1/c bridged via E3 share PC!
    assert pc[0] == pc[1]
    assert pc[2] == pc[3] == pc[4]
    assert pc[0] != pc[2]
    folds = [(np.array([0, 1]), np.array([2, 3, 4])), (np.array([2, 3, 4]), np.array([0, 1]))]
    _assert_zero_group_overlap(folds, pc, "test_pc")
    _assert_zero_group_overlap(folds, dois, "test_doi")

    p_v2 = REPO_ROOT / "data" / "processed" / "level2" / "in_vitro_registry_v2.parquet"
    if p_v2.is_file():
        df = pd.read_parquet(p_v2)
        if "compilation_release_year" in df.columns:
            clar = df[df["source_registry"] == "clarifi"]
            assert int(clar["publication_year_verified"].notna().sum()) == 0
            assert int(clar["compilation_release_year"].notna().sum()) == len(clar)


def test_m04_m05_anatomy_clustered_stats_and_tango_null() -> None:
    """M-04/M-05: Anatomy-clustered bootstrap & boundary-null Tango Type I error <= 0.025."""
    rng = np.random.default_rng(2026)
    case_idx = np.repeat(np.arange(30), 10)
    pp_s = rng.uniform(0.3, 0.5, size=300)
    pp_m = pp_s + 0.08
    tx_s = np.zeros(300, dtype=bool)
    tx_m = np.zeros(300, dtype=bool)
    res = compute_anatomy_clustered_inference(case_idx, pp_s, pp_m, tx_s, tx_m, n_boot=500, seed=7)
    assert res["n_unique_anatomies"] == 30
    assert res["delta_p_plus_wilcoxon_branch"] in ("EXACT", "TIE_CORRECTED_ASYMPTOTIC_NORMAL")
    assert res["median_delta_p_plus_ci95"][0] > 0.0

    # Paired subject-level multinomial boundary-null checks (n_mc=4,000, alpha=0.025 -> <= 0.032)
    from scipy import stats as sp_stats

    n_mc = 4000
    scenarios = (
        ("balanced_2str_mod", np.array([500, 500], np.int64), [(0.05, 0.06, 0.04, 0.85)] * 2),
        ("imbal_3str_low", np.array([200, 500, 1300], np.int64), [(0.03, 0.03, 0.01, 0.93)] * 3),
    )
    for label, sn, probs in scenarios:
        n10 = np.empty((n_mc, sn.size), dtype=np.int64)
        n01 = np.empty((n_mc, sn.size), dtype=np.int64)
        for s_i, (n_s, pr) in enumerate(zip(sn.tolist(), probs, strict=True)):
            dr = rng.multinomial(n_s, pr, size=n_mc)
            n10[:, s_i], n01[:, s_i] = dr[:, 1], dr[:, 2]
        p_vals, _ = stratified_maxsafe_tango_logp_and_p(n10, n01, sn, d0=0.02)
        emp = float(np.mean(p_vals <= 0.025))
        assert emp <= 0.032, f"{label} inflated Tango Type I error: {emp:.4f}"

    # Scenario (c): 2-component IUT boundary null (C1: delta=0.02 AND C2: p_mpc=0.12)
    sn_c = np.array([500, 500], dtype=np.int64)
    n10_c = np.empty((n_mc, 2), dtype=np.int64)
    n01_c = np.empty((n_mc, 2), dtype=np.int64)
    k_mpc_c = np.zeros(n_mc, dtype=np.int64)
    for s_i in range(2):
        dr = rng.multinomial(int(sn_c[s_i]), [0.06, 0.06, 0.04, 0.84], size=n_mc)
        n10_c[:, s_i], n01_c[:, s_i] = dr[:, 1], dr[:, 2]
        k_mpc_c += dr[:, 0] + dr[:, 1]
    p_c1, _ = stratified_maxsafe_tango_logp_and_p(n10_c, n01_c, sn_c, d0=0.02)
    p_c2 = sp_stats.binom.cdf(k_mpc_c, int(np.sum(sn_c)), 0.12)
    emp_iut = float(np.mean(np.maximum(p_c1, p_c2) <= 0.025))
    assert emp_iut <= 0.032, f"iut_boundary inflated Type I error: {emp_iut:.4f}"


def test_m06_dahanca_6fx_and_5fx_distinct() -> None:
    """M-06: DAHANCA_6fx (6 fx/wk Mon-Sat, 33 fx) & DAHANCA_5fx are both present & distinct."""
    cat = build_exhaustive_catalog("1A_HNSCC_Pure", smoke=True)
    by_name = {sc.name: sc for sc in cat}
    assert "DAHANCA_6fx" in by_name and "DAHANCA_5fx" in by_name
    d6, d5 = by_name["DAHANCA_6fx"], by_name["DAHANCA_5fx"]
    assert len(d6.doses) == 33 and sum(d6.doses) == pytest.approx(66.0)
    assert len(d5.doses) == 33 and sum(d5.doses) == pytest.approx(66.0)
    assert d6.starts_h[-1] < d5.starts_h[-1]
    assert d6.starts_h[-1] / 24.0 == pytest.approx(37.0)
    assert d5.starts_h[-1] / 24.0 == pytest.approx(44.0)


def test_m08_lookahead_truncation_audit_runs() -> None:
    """M-08: Truncation diagnostic quantifies max/mean |err| between top-K & full particles."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coh = load_l2_cohort("3_PROSTATE", dev)
    kin = coh.kinetics
    n_p = 32
    pf_t = {
        "n0_default": torch.full((n_p,), 1e7, dtype=torch.float64, device=dev),
        "alpha_s": torch.linspace(0.18, 0.30, n_p, dtype=torch.float64, device=dev),
        "rho_t_gy": torch.full((n_p,), kin.rho_t_gy, dtype=torch.float64, device=dev),
        "t_k_h": torch.full((n_p,), kin.t_k_h, dtype=torch.float64, device=dev),
        "t_eff_h": torch.full((n_p,), kin.t_eff_h, dtype=torch.float64, device=dev),
        "t_half_t_h": torch.full((n_p,), kin.t_half_t_h, dtype=torch.float64, device=dev),
        "oer_alpha": torch.full((n_p,), kin.oer_alpha, dtype=torch.float64, device=dev),
        "oer_beta": torch.full((n_p,), kin.oer_beta, dtype=torch.float64, device=dev),
        "f_s0": torch.full((n_p,), kin.f_s0, dtype=torch.float64, device=dev),
        "f_r0": torch.full((n_p,), kin.f_r0, dtype=torch.float64, device=dev),
        "f_h0": torch.full((n_p,), kin.f_h0, dtype=torch.float64, device=dev),
    }
    w_pf = np.full((1, n_p), 1.0 / n_p, dtype=np.float64)
    d_c = np.full((1, 12, 5), 3.0, dtype=np.float64)
    t_c = np.broadcast_to((np.arange(5) * 24.0)[None, None, :], (1, 12, 5)).copy()
    dr_c = np.full((1, 12, 5), 360.0, dtype=np.float64)
    m_c = np.ones((1, 12, 5), dtype=bool)
    eval_mask = np.ones((1, 12), dtype=bool)
    aud = audit_top_k_lookahead_truncation(
        d_c, t_c, dr_c, m_c, np.array([0.0]), pf_t, w_pf, kin, dev, eval_mask=eval_mask, m_pred=8
    )
    assert aud["m_pred"] == 8.0 and aud["n_particles_full"] == 32.0
    assert aud["n_decisions_audited"] == 1.0
    assert 0.0 <= aud["action_agreement_rate"] <= 1.0
    assert math.isfinite(aud["max_abs_err"]) and aud["max_abs_err"] >= 0.0
    assert math.isfinite(aud["max_chosen_etcp_regret"]) and aud["max_chosen_etcp_regret"] >= 0.0


def test_minor_cell_cycle_rk4_convergence_and_unsorted_rejection() -> None:
    """m-01/m-02/m-07: Reject unsorted starts_h; verify RK4 convergence & mass conservation."""
    d = np.array([4.0, 4.0, 4.0])
    with pytest.raises(ValueError, match="sorted"):
        simulate_cell_cycle_sync(d, np.array([0.0, 48.0, 24.0]), np.full(3, 360.0), alpha=0.3, beta=0.03)  # noqa: E501

    gaps = np.array([10.0, 10.0])
    l1, _, _, neg1, dr1 = _run_3comp_raw(d, gaps, alpha=0.3, beta=0.03, t_cycle_h=24.0, b_arrest=1.8, tau_block_h=8.0, step_h=0.5)  # noqa: E501
    l2, _, _, neg2, dr2 = _run_3comp_raw(d, gaps, alpha=0.3, beta=0.03, t_cycle_h=24.0, b_arrest=1.8, tau_block_h=8.0, step_h=0.25)  # noqa: E501
    l3, _, _, _, _ = _run_3comp_raw(d, gaps, alpha=0.3, beta=0.03, t_cycle_h=24.0, b_arrest=1.8, tau_block_h=8.0, step_h=0.125)  # noqa: E501
    assert abs(l2 - l3) < abs(l1 - l2) + 1e-12
    assert max(neg1, neg2) < 1e-9
    assert max(dr1, dr2) < 1e-9


def test_minor_complete_repair_vs_markov_crosscheck() -> None:
    """m-06: Max |NTCP_complete - NTCP_markov| for 2 Gy x 24 h @ 360 Gy/h is negligible."""
    specs = [s for s in load_ntcp_registry_specs() if s.model_family == "LKB"]
    n_fx = 30
    d_t = torch.full((1, n_fx), 2.0, dtype=torch.float64)
    t_t = torch.arange(n_fx, dtype=torch.float64).unsqueeze(0) * 24.0
    dr_t = torch.full((1, n_fx), 360.0, dtype=torch.float64)
    m_t = torch.ones((1, n_fx), dtype=torch.bool)
    s_t = torch.linspace(0.1, 1.0, 20, dtype=torch.float64).unsqueeze(0)
    v_t = torch.full((1, 20), 0.05, dtype=torch.float64)
    max_diff = 0.0
    for sp in specs:
        rep = markov_lea_catcheside_cuda(d_t, t_t, dr_t, sp.t_half_o_h, m_t)
        nt_mk, _, _ = eval_lkb_from_qeff_cuda(
            torch.tensor([[60.0]], dtype=torch.float64), rep.q_eff_total,
            s_t, v_t, float(sp.td50_gy or 50.0), float(sp.m_val or 0.1),
            float(sp.n_val or 1.0), float(sp.rho_o_gy),
        )
        nt_cr, _, _ = eval_lkb_from_qeff_cuda(
            torch.tensor([[60.0]], dtype=torch.float64),
            torch.tensor([n_fx * 4.0], dtype=torch.float64),
            s_t, v_t, float(sp.td50_gy or 50.0), float(sp.m_val or 0.1),
            float(sp.n_val or 1.0), float(sp.rho_o_gy),
        )
        max_diff = max(max_diff, float(abs(nt_mk.item() - nt_cr.item())))
    assert max_diff < 0.01, f"Unexpected complete-vs-Markov delta: {max_diff}"


def test_m07_track_b_no_silent_fallback_when_infeasible() -> None:
    """M-07: Track B returns None + NO_FEASIBLE_TRACK_B_SCHEDULE when zero elites pass cv<=1e-12."""
    from dataclasses import replace

    from rfie.level2.l2_search_track_a_b import run_l2_track_nsga3

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coh = load_l2_cohort("3_PROSTATE", dev)
    # Impossible OAR ceiling (tau = 0.0) forces every candidate to violate cv > 1e-12.
    tight_specs = tuple(replace(sp, tau=0.0) for sp in coh.oar_specs)
    coh_infeas = replace(coh, oar_specs=tight_specs)
    res = run_l2_track_nsga3(
        coh_infeas, track="B", pop_size=8, n_gens=1, max_gens=1, n_seeds=1
    )
    assert res["status"] == "NO_FEASIBLE_TRACK_B_SCHEDULE"
    assert res["champion_max_control"] is None
    assert res["map_elites_cells"] == 0
