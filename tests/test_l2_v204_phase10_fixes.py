"""v2.0.4 Phase 10 behavioural verification tests (M-01, M-03, M-05)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from rfie.config import REPO_ROOT
from rfie.level2.l2_mpc_guards import (
    compute_anatomy_clustered_inference,
    select_safe_action_l2_with_edic,
)
from rfie.level2.l2_mpc_helpers import compute_adverse_oar_susceptibility_stress_audit
from rfie.simulation.h4_oc_suite import (
    compute_site_iut_pvalue,
    run_complete_h4_oc_suite,
    sequential_holm_fwer,
)

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from l2_build_invitro_v2 import _compute_chrono_split
from l2_rtdose_geometry import (
    audit_cached_portpy_dicoms,
    load_validated_rtdose,
    verify_ct_h5_to_rtdose_bbox,
)


def _fake_rtdose() -> SimpleNamespace:
    arr = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) * 100.0
    return SimpleNamespace(
        DoseUnits="GY", DoseGridScaling=0.01, FrameOfReferenceUID="1.2.3.4",
        ImagePositionPatient=[0.0, 0.0, 0.0], PixelSpacing=[10.0, 10.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        GridFrameOffsetVector=[0.0, 10.0], pixel_array=arr,
    )


def test_m01_pending_status_and_disjoint_ct_bbox_rejected() -> None:
    """M-01: load_validated_rtdose stays PENDING; shifted CT bbox fails explicitly."""
    vd, err = load_validated_rtdose(_fake_rtdose(), allow_external_h5_ct_without_for_uid=True)
    assert err is None and vd is not None
    assert vd.for_uid_pairing_mode == "PORTPY_H5_CT_UID_ABSENT_PENDING_GEOMETRY_CHECK"

    ct_ok = {
        "origin_xyz_mm": [-10.0, -10.0, -10.0], "resolution_xyz_mm": [10.0, 10.0, 10.0],
        "size_xyz_mm": [10, 10, 10], "direction": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    }
    res_ok = verify_ct_h5_to_rtdose_bbox(vd, ct_ok)
    assert res_ok["bbox_overlap_ok"] is True
    assert res_ok["pairing_status"] == "PORTPY_H5_CT_UID_ABSENT_BBOX_OVERLAP_VERIFIED"
    assert res_ok["dose_inside_ct_bbox_frac"] == 1.0

    ct_bad = dict(ct_ok, origin_xyz_mm=[500.0, 500.0, 500.0])
    res_bad = verify_ct_h5_to_rtdose_bbox(vd, ct_bad)
    assert res_bad["bbox_overlap_ok"] is False
    assert res_bad["dose_inside_ct_bbox_frac"] == 0.0
    assert res_bad["pairing_status"] == "PORTPY_H5_CT_BBOX_CHECK_FAILED"


def test_m03_lowercase_exp_keys_and_pmid_doi_crosswalk_merge() -> None:
    """M-03: Mixed-case experiment keys AND PMID<->DOI crosswalk rows merge into 1 component."""
    df = pd.DataFrame({
        "source_doi_or_id": ["10.1000/a", "10.2000/b", "pmid:99999", "10.3000/c", "10.4000/d"],
        "experiment_identity_key": ["EXP_01", "exp_01", "E_PMID", "E_DOI", "E_OTHER"],
        "publication_year_verified": [2011, 2015, 2012, 2017, 2020],
        "is_single_compilation_release": [False, False, False, False, False],
    })
    cw: dict[str, str | None] = {"99999": "10.3000/c"}
    info, labels = _compute_chrono_split(df, pmid_to_doi=cw)
    assert labels["0"] == labels["1"]
    assert labels["2"] == labels["3"]
    assert info["cross_registry_pmid_doi_collisions"] == 1
    assert info["intra_component_year_discordant_count"] == 2
    assert info["paper_cluster_overlap_count"] == 0
    assert info["doi_overlap_count"] == 0 and info["experiment_key_overlap_count"] == 0


def test_m05_ndarray_lengths_and_sequential_holm_fwer() -> None:
    """M-05: 0/1/2/5-elem ndarrays safe; sequential Holm enforces step-down stop & true nulls."""
    for k in (0, 1, 2, 5):
        out = compute_site_iut_pvalue(
            -3.0, 2, 200,
            np.full((k,), -3.0, dtype=np.float64),
            np.zeros((k,), dtype=np.int64),
            np.zeros((k,), dtype=np.float64),
        )
        assert out["serial_components_included"] is (k > 0)

    # Global null: step 1 fails (0.007 > 0.00625) -> must stop before step 2 (0.008 <= 0.00833)!
    assert sequential_holm_fwer(
        np.array([[0.007, 0.008, 0.5, 0.5]]), 0.025, np.array([True, True, True, True])
    ) == 0.0

    # Mixed null: rejecting false null (1e-6) is NOT a Type I error; step 2 (0.009 > 0.00833) stops!
    assert sequential_holm_fwer(
        np.array([[1e-6, 0.009, 0.5, 0.5]]), 0.025, np.array([False, True, True, True])
    ) == 0.0

    res = run_complete_h4_oc_suite(np.random.default_rng(7), M_stress=3000, M_iut=4000)
    ih = res["site_level_iut_holm_procedure"]
    assert ih["four_site_holm_global_null_fwer_check"]["with_veto_pct"] <= 2.5
    assert ih["four_site_holm_mixed_null_fwer_check"]["with_veto_pct"] <= 2.5


def test_m01_missing_ct_metadata_fails_closed(tmp_path: Path) -> None:
    """M-01: Missing CT_MetaData.json fails closed (never counted as valid)."""
    dcm_path = tmp_path / "Patient_X" / "DicomFiles" / "rt_dose_echo_imrt.dcm"
    dcm_path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"  # type: ignore[assignment]
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(dcm_path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.DoseUnits = "GY"
    ds.DoseGridScaling = 0.01
    ds.FrameOfReferenceUID = generate_uid()
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    ds.PixelSpacing = [2.0, 2.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.GridFrameOffsetVector = [0.0, 2.0]
    ds.Rows = 3
    ds.Columns = 4
    ds.NumberOfFrames = 2
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = np.zeros((2, 3, 4), dtype=np.uint16).tobytes()
    pydicom.dcmwrite(str(dcm_path), ds, enforce_file_format=True)

    res = audit_cached_portpy_dicoms(tmp_path)
    assert res["total_dicoms_audited"] == 1
    assert res["failure_count"] == 1
    assert res["valid_count"] == 0
    assert res["ct_meta_missing_count"] == 1
    assert res["ct_bbox_verified_count"] == 0
    assert "MISSING_CT_METADATA" in res["failures"].values()


def test_major06_asymmetric_sign_permutation_and_skewness() -> None:
    """MAJOR-06: Asymmetric diffs yield exact Sign, permutation & skewness telemetry."""
    # Right-skewed diffs: 15 tiny +, 3 tiny -, 2 huge +, 2 zeros.
    dp = np.array(
        [0.01] * 15 + [-0.01] * 3 + [0.80, 0.90, 0.0, 0.0], dtype=np.float64
    )
    n_c = dp.size
    case_idx = np.arange(n_c, dtype=np.int64)
    p_std = np.full(n_c, 0.20, dtype=np.float64)
    p_mpc = p_std + dp
    # All 22 cases have dc_c = 0.0 < +0.02 (strictly below NI margin).
    tox_s = np.zeros(n_c, dtype=bool)
    tox_m = np.zeros(n_c, dtype=bool)

    out = compute_anatomy_clustered_inference(
        case_idx, p_std, p_mpc, tox_s, tox_m, n_boot=500, n_perm=2000, seed=123
    )
    assert out["wilcoxon_estimand_label"] == "paired_location_shift_signed_rank"
    assert out["delta_p_plus_sign_n_pos"] == 17
    assert out["delta_p_plus_sign_n_nonzero"] == 20
    assert out["delta_p_plus_n_zeros"] == 2
    assert out["delta_p_plus_skewness"] > 1.5
    assert 0.0 < out["delta_p_plus_sign_test_p"] < 0.01
    assert 0.0 < out["delta_p_plus_permutation_p"] < 0.02
    assert out["delta_comp_ni_sign_n_below"] == n_c
    assert out["delta_comp_ni_sign_test_p"] < 1e-5
    assert out["delta_comp_ni_permutation_p"] < 1e-2
    assert out["delta_comp_n_zeros"] == n_c
    assert out["delta_comp_skewness"] == 0.0


def test_major04_adverse_oar_susceptibility_stress_audit_posthoc() -> None:
    """MAJOR-04: Post-hoc td50_mult stress audit populates cleanly without mutating inputs."""
    v = 20
    td_vals = np.linspace(0.75, 1.25, v, dtype=np.float64)
    vp = SimpleNamespace(v_patients=v, inner_re={"spinal_cord": {"td50_mult": td_vals}})
    nt_s = np.full((v, 1), 0.03, dtype=np.float64)
    nt_m = np.full((v, 1), 0.03, dtype=np.float64)
    # Most susceptible 4 VPs (bottom 20%) have realized RE NTCP > 10%.
    nt_m[:4, 0] = 0.14
    tox_s = np.zeros((v, 1), dtype=bool)
    tox_m = np.zeros((v, 1), dtype=bool)
    tox_m[:2, 0] = True
    sim = SimpleNamespace(
        tox_std=tox_s, tox_mpc=tox_m, ntcp_std=nt_s, ntcp_mpc=nt_m,
        p_plus_std=np.full(v, 0.40, dtype=np.float64),
        p_plus_mpc=np.full(v, 0.50, dtype=np.float64),
    )
    vp_no_safe = np.zeros(v, dtype=bool)
    vp_no_safe[0] = True  # 1 of the 4 exceeding VPs was flagged no_safe; 3 were cleared.

    td_before = td_vals.copy()
    aud = compute_adverse_oar_susceptibility_stress_audit(vp, sim, vp_no_safe)  # type: ignore[arg-type]
    assert np.array_equal(td_vals, td_before)
    assert aud["oar_guard_susceptibility_mode"] == (
        "BLIND_NOMINAL_OAR_SUSCEPTIBILITY_WITH_CORRELATED_COPULA_GUARD"
    )
    assert aud["uses_realized_td50_mult_posthoc_only"] is True
    assert aud["bottom_25pct_most_susceptible"]["n_vp"] == 5
    assert aud["bottom_10pct_most_susceptible"]["n_vp"] == 2
    assert aud["bottom_10pct_most_susceptible"]["hat_p_comp_mpc"] == 1.0
    assert aud["nominal_guard_accept_count"] == 19
    assert aud["nominal_guard_accept_re_exceed_count"] == 3
    assert aud["nominal_guard_accept_re_exceed_rate"] == round(3 / 20, 6)
    assert aud["realized_binary_tox_rate_given_cleared"] == round(1 / 19, 6)


def test_f01_fallback_separates_comp_cap_unmet_from_baseline_nonworsening() -> None:
    """F-01: CRT-like fallback separates comp-cap unmet from baseline non-worsening."""
    n_act = 12
    feas_act = np.zeros((1, n_act), dtype=bool)
    e_tcp = np.zeros((1, n_act), dtype=np.float64)
    p_comp_pred = np.full((1, n_act), 0.22, dtype=np.float64)
    comp_std_guard = np.array([0.24], dtype=np.float64)
    early_ok = np.array([False], dtype=bool)
    sched_feas = np.ones((1, n_act), dtype=bool)
    ed_ok = np.ones((1, n_act), dtype=bool)
    oar_ok = np.ones((1, n_act), dtype=bool)
    comp_ok = np.zeros((1, n_act), dtype=bool)  # 0.22 > comp_cap 0.085

    tel: dict[str, int] = {}
    best_a, fb_used = select_safe_action_l2_with_edic(
        feas_act, e_tcp, p_comp_pred, comp_std_guard, early_ok,
        sched_feas=sched_feas, ed_ok=ed_ok, oar_ok=oar_ok, comp_ok=comp_ok,
        telemetry_out=tel,
    )
    assert bool(fb_used[0]) is True
    assert int(best_a[0]) < n_act - 1  # chose protective non-escalating action
    assert tel["fallback_nonworsening_vs_baseline_count"] == 1
    assert tel["fallback_comp_cap_unmet_count"] == 1
    assert tel["fallback_comp_cap_pass_count"] == 0
    assert tel["fallback_oar_pass_count"] == 1
    assert tel["fallback_edic_pass_count"] == 1
    assert tel["fallback_sched_pass_count"] == 1
    assert tel["true_residual_worsening_or_edic_breach_count"] == 0
    assert tel["residual_guard_breach_count"] == 0


def test_f04_all_manifest_csvs_have_consistent_column_width() -> None:
    """F-04: Every CSV under manifests/ parses cleanly with uniform row column width."""
    csv_files = sorted((REPO_ROOT / "manifests").rglob("*.csv"))
    assert csv_files, "Expected manifest CSV files under manifests/"
    for csv_p in csv_files:
        with csv_p.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        assert rows, f"Empty CSV: {csv_p}"
        hdr_len = len(rows[0])
        for idx, row in enumerate(rows[1:], start=2):
            assert len(row) == hdr_len, (
                f"{csv_p}:{idx} has {len(row)} columns, expected {hdr_len}: {row}"
            )
