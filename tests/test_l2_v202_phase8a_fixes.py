"""v2.0.2 Phase 8A behavioral verification tests (C-01, M-01, M-03, M-04, M-07, crosscheck)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_mpc_guards import (
    apply_anatomy_clustered_holm,
    compute_anatomy_clustered_inference,
    select_safe_action_l2_with_edic,
)
from rfie.level2.l2_physics_core import evaluate_l2_batch
from rfie.level2.l2_search_track_a_b import compute_track_b_violation

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import l2_independent_math_crosscheck as xchk
from l2_ingest_portpy_patients import _process_patient
from l2_rtdose_geometry import load_validated_rtdose
from run_l2_phase4a_calibration import _build_paper_cluster_ids


def _base_rtdose() -> SimpleNamespace:
    arr = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    return SimpleNamespace(
        DoseUnits="GY", DoseGridScaling=0.01, FrameOfReferenceUID="1.2.3.4",
        ImagePositionPatient=[10.0, 20.0, 100.0], PixelSpacing=[2.0, 3.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        GridFrameOffsetVector=[0.0, 5.0], pixel_array=arr * 100.0,
    )


def test_c01_edic_exhaustion_halts_without_breach_when_stop_safe() -> None:
    """When all dose-adding actions fail ed_ok but EARLY_STOP obeys ed_ok: halt, 0 breaches."""
    n_act = 12
    ed_ok = np.zeros((2, n_act), dtype=bool)
    ed_ok[:, -1] = True  # EARLY_STOP obeys EDIC ceiling
    tel: dict[str, int] = {}
    best_a, fb = select_safe_action_l2_with_edic(
        np.zeros((2, n_act), bool), np.full((2, n_act), 0.5), np.full((2, n_act), 0.02),
        np.full(2, 0.05), np.array([False, True]),
        sched_feas=np.ones((2, n_act), bool), ed_ok=ed_ok,
        oar_ok=np.ones((2, n_act), bool), comp_ok=np.ones((2, n_act), bool), telemetry_out=tel,
    )
    assert bool(np.all(fb)) and bool(np.all(best_a == n_act - 1))
    assert tel["edic_no_safe_halt_count"] == 2
    assert tel["edic_residual_breach_count"] == 0
    assert tel["residual_guard_breach_count"] == 0


def test_m04_anatomy_clustered_holm_uses_unique_anatomy_p_values() -> None:
    """Holm runs strictly on unique-anatomy p-values; N=3 synthetic marked untestable."""
    rng = np.random.default_rng(123)
    sites_out = {}
    for cid, n_u in (("1A_HNSCC_Pure", 31), ("2A_NSCLC_Belderbos_RT", 96), ("3_PROSTATE", 115)):
        ci = np.repeat(np.arange(n_u), 20)
        pp_s = rng.uniform(0.2, 0.4, size=ci.size)
        pp_m = pp_s + 0.15
        tx_s = rng.random(ci.size) < 0.06
        tx_m = np.zeros(ci.size, dtype=bool)
        sites_out[cid] = {
            "anatomy_clustered_inference": compute_anatomy_clustered_inference(
                ci, pp_s, pp_m, tx_s, tx_m, n_boot=200, seed=7,
            )
        }
        assert sites_out[cid]["anatomy_clustered_inference"]["anatomy_cluster_testable"] is True

    h = apply_anatomy_clustered_holm(
        sites_out, ["1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE"]
    )
    assert h["estimand_scope"] == "UNIQUE_ANATOMY_CLUSTERED_PRIMARY_INFERENCE"
    assert h["all_primary_safety_confirmed"] is True
    assert h["all_primary_efficacy_confirmed"] is True
    for s in h["primary_sites"]:
        assert h["safety_raw_p_by_site"][s] == sites_out[s]["anatomy_clustered_inference"]["p_safety_iut_anatomy"]  # noqa: E501

    gbm = compute_anatomy_clustered_inference(
        np.repeat(np.arange(3), 50), np.full(150, 0.3), np.full(150, 0.4),
        np.zeros(150, bool), np.zeros(150, bool), n_boot=100, seed=1,
    )
    assert gbm["anatomy_cluster_testable"] is False
    assert "N_unique=3" in gbm["untestable_reason"]


def test_m01_strict_missing_tag_and_nan_rejection(tmp_path: Path) -> None:
    """M-01: Missing FoR (when expected), missing IOP, NaN PixelSpacing & missing CT direction."""
    ds_no_for = _base_rtdose()
    del ds_no_for.FrameOfReferenceUID
    assert load_validated_rtdose(ds_no_for, expected_frame_of_ref_uid="1.2.3.4")[1] == "missing_frame_of_reference_uid"  # noqa: E501

    ds_no_iop = _base_rtdose()
    del ds_no_iop.ImageOrientationPatient
    assert load_validated_rtdose(ds_no_iop, expected_frame_of_ref_uid="1.2.3.4")[1] == "missing_iop"

    ds_nan_ps = _base_rtdose()
    ds_nan_ps.PixelSpacing = [float("nan"), 3.0]
    assert load_validated_rtdose(ds_nan_ps, expected_frame_of_ref_uid="1.2.3.4")[1] == "invalid_ipp_or_pixel_spacing"  # noqa: E501

    # Fail-closed FrameOfReferenceUID checks (v2.0.3 Phase 9A)
    assert load_validated_rtdose(_base_rtdose())[1] == "missing_expected_frame_of_reference_uid"
    assert load_validated_rtdose(ds_no_for, allow_external_h5_ct_without_for_uid=True)[1] == "missing_frame_of_reference_uid"  # noqa: E501

    # Missing CT direction in _process_patient must reject (no identity fallback!)
    ct_j = tmp_path / "CT_MetaData.json"
    ct_j.write_text(json.dumps({"origin_xyz_mm": [0, 0, 0], "resolution_xyz_mm": [1, 1, 1]}))
    sm_j = tmp_path / "StructureSet_MetaData.json"
    sm_j.write_text("[]")
    h5_p = tmp_path / "s.h5"
    h5_p.write_bytes(b"")
    dc_p = tmp_path / "d.dcm"
    dc_p.write_bytes(b"")
    import l2_ingest_portpy_patients as ing

    orig_dl = ing._dl_retry
    ing._dl_retry = lambda rel, retries=5: Path(rel)  # type: ignore[assignment]
    try:
        row = {
            "patient_id": "P1", "ct_metadata": str(ct_j), "structureset_metadata": str(sm_j),
            "structureset_data": str(h5_p), "rt_dose_echo_imrt": str(dc_p),
        }
        _, _, err = _process_patient(row, "NSCLC", {}, drop_raw_after=False)
        assert err == "missing_ct_direction"
    finally:
        ing._dl_retry = orig_dl


def test_m07_track_b_rejects_dark_gap_only_and_ott_only_violations() -> None:
    """M-07: Track B cv > 0 when ONLY min_dark_gap_h=2.0h OR ONLY OTT=2.5d violates."""
    assert float(compute_track_b_violation(np.array([10.0]), np.array([2.0]))[0]) == 2.0
    assert float(compute_track_b_violation(np.array([2.5]), np.array([24.0]))[0]) == 1.5
    assert float(compute_track_b_violation(np.array([10.0]), np.array([4.0]))[0]) == 0.0


def test_m03_doi_normalization_merges_equivalent_prefixes() -> None:
    """M-03: Case/scheme DOI variants merge into a single paper cluster."""
    dois = np.array(["https://doi.org/10.1002/ABC", "http://dx.doi.org/10.1002/abc", "doi:10.1002/abc"])  # noqa: E501
    exps = np.array(["E1", "E2", "E3"])
    pc = _build_paper_cluster_ids(dois, exps)
    assert len(set(pc.tolist())) == 1


def test_finite_pulse_zero_import_crosscheck_matches_core_below_1e6() -> None:
    """Compare zero-rfie-import finite-pulse Markov kernel vs evaluate_l2_batch on 5 NSCLC."""
    assert xchk._verify_contiguous_pulse_collapse() < 1e-10
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coh = load_l2_cohort("2A_NSCLC_Belderbos_RT", dev)
    p3 = json.loads((REPO_ROOT / "results" / "level2" / "l2_phase3_search_summary.json").read_text(encoding="utf-8"))  # noqa: E501
    ch = p3["configs"]["2A_NSCLC_Belderbos_RT"]["candidate_roles"]["track_a_max_control"]
    d_mod = [float(x) for x in ch["doses"]]
    t_mod = [float(x) for x in ch["starts_h"]]
    dr_mod = [float(ch.get("dose_rate_gy_h", 360.0))] * len(d_mod)
    d_std = [2.0] * 30
    t_std = [float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(30)]
    dr_std = [360.0] * 30

    df = pd.read_parquet(REPO_ROOT / "data" / "processed" / "level2" / "portpy_nsclc_20bin_dvhs.parquet")  # noqa: E501
    max_diff = 0.0
    for sched_d, sched_t, sched_dr in ((d_std, t_std, dr_std), (d_mod, t_mod, dr_mod)):
        ev = evaluate_l2_batch(
            torch.tensor([sched_d], dtype=torch.float64, device=dev),
            torch.tensor([sched_t], dtype=torch.float64, device=dev),
            torch.tensor([sched_dr], dtype=torch.float64, device=dev),
            torch.ones((1, len(sched_d)), dtype=torch.bool, device=dev), coh,
        )
        # Check mean across cohort matches independent mean across all 96 patients < 1e-6
        for sp in coh.oar_specs:
            if sp.model_family != "LKB":
                continue
            q_ind = xchk.markov_repair_q(sched_d, sched_t, sched_dr, sp.t_half_o_h)
            vals = []
            for pat in sorted(df["patient_id"].unique().tolist()):
                r = df[(df["patient_id"] == pat) & (df["organ_id"] == sp.organ_id)].iloc[0]
                vals.append(xchk.lkb_ntcp_from_qeff(
                    list(r["s_Ok"]), list(r["v_Ok"]), sum(sched_d), q_ind,
                    float(sp.td50_gy or 0.0), float(sp.m_val or 0.1),
                    float(sp.n_val or 1.0), float(sp.rho_o_gy),
                ))
            diff = abs(float(np.max(vals)) - float(ev.oar_ntcp_by_organ[sp.organ_id].item()))
            max_diff = max(max_diff, diff)
    assert max_diff < 1e-6, f"Finite-pulse crosscheck max_diff={max_diff}"


def test_v203_component_chrono_split_and_discordant_years() -> None:
    """M-03: Mixed-case DOI aliases + discordant row years receive ONE split label."""
    from l2_build_invitro_v2 import _compute_chrono_split

    df = pd.DataFrame({
        "source_doi_or_id": ["https://doi.org/10.1000/ABC", "10.1000/abc", "10.2000/xyz", "10.3000/zzz"],  # noqa: E501
        "experiment_identity_key": ["E1", "E2", "E3", "E4"],
        "publication_year_verified": [2012, 2016, 2010, 2020],
        "is_single_compilation_release": [False, False, False, False],
    })
    info, labels = _compute_chrono_split(df)
    assert info["intra_component_year_discordant_count"] == 1
    assert info["doi_overlap_count"] == 0 and info["paper_cluster_overlap_count"] == 0
    assert labels["0"] == labels["1"]


def test_v203_anatomy_serial_veto_m05_array_and_m08_zero_decisions() -> None:
    """M-04 pure anatomy veto, M-05 array truth check + sup var, M-08 honest None status."""
    from rfie.level2.l2_h4_oc_audit import numerical_multistratum_sup_var
    from rfie.level2.l2_lookahead_audit import audit_top_k_lookahead_truncation
    from rfie.simulation.h4_oc_suite import compute_site_iut_pvalue

    # Case 0 has 100 VPs with 0.02 serial tox; cases 1..9 have 1 VP each with 0.0 tox.
    # Anatomy mean = 0.02/10 = 0.002 <= 0.005, while pooled VP mean = 2/109 = 0.018 > 0.005!
    ci = np.concatenate([np.zeros(100, np.int64), np.arange(1, 10, dtype=np.int64)])
    ser = np.zeros(ci.size, dtype=bool)
    ser[:2] = True
    res = compute_anatomy_clustered_inference(
        ci, np.full(ci.size, 0.3), np.full(ci.size, 0.5),
        np.zeros(ci.size, bool), np.zeros(ci.size, bool),
        serial_mpc_by_organ={"spinal_cord": ser}, n_boot=100, seed=1,
    )
    assert res["anatomy_serial_veto"] is False
    assert res["secondary_vp_serial_veto"] is True

    # M-05: NumPy arrays do not raise ValueError; bounded numerical supremum runs cleanly.
    iut = compute_site_iut_pvalue(-3.0, 2, 200, np.array([-3.0]), np.array([0]), np.array([0.0]))
    assert iut["serial_components_included"] is True
    sup = numerical_multistratum_sup_var(np.array([667, 668, 665], np.int64), d0=0.02, n_grid=7)
    assert sup["n_feasible_grid_points"] > 0

    # M-08: Zero multi-action feasible sets emit NOT_EVALUATED + None (never 1.0!).
    dev = torch.device("cpu")
    coh = load_l2_cohort("3_PROSTATE", dev)
    kin = coh.kinetics
    pf_t = {k: torch.full((4,), float(v), dtype=torch.float64) for k, v in (
        ("n0_default", 1e7), ("alpha_s", 0.25), ("rho_t_gy", kin.rho_t_gy),
        ("t_k_h", kin.t_k_h), ("t_eff_h", kin.t_eff_h), ("t_half_t_h", kin.t_half_t_h),
        ("oer_alpha", kin.oer_alpha), ("oer_beta", kin.oer_beta),
        ("f_s0", kin.f_s0), ("f_r0", kin.f_r0), ("f_h0", kin.f_h0),
    )}
    em = np.zeros((1, 12), dtype=bool)
    em[0, -1] = True  # only EARLY_STOP feasible -> 0 multi-action sets
    aud = audit_top_k_lookahead_truncation(
        np.full((1, 12, 2), 2.0), np.broadcast_to([0.0, 24.0], (1, 12, 2)).copy(),
        np.full((1, 12, 2), 360.0), np.ones((1, 12, 2), bool), np.array([0.0]),
        pf_t, np.full((1, 4), 0.25), kin, dev, eval_mask=em, m_pred=2,
    )
    assert aud["status"] == "NOT_EVALUATED_NO_MULTI_ACTION_FEASIBLE_SET"
    assert aud["action_agreement_rate"] is None and aud["regret_gate_passed"] is None
