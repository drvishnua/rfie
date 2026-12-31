"""v2.0.4 Phase 10 behavioural verification tests (M-01, M-03, M-05)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pydicom
import pytest
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_mpc_guards import (
    compute_anatomy_clustered_inference,
    select_safe_action_l2_with_edic,
)
from rfie.level2.l2_mpc_helpers import compute_adverse_oar_susceptibility_stress_audit
from rfie.level2.l2_physics_core import evaluate_l2_batch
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


def test_f10_verify_upstream_inputs_fail_closed(tmp_path: Path) -> None:
    """F-10: _verify_upstream_inputs rejects missing/corrupt/escaping manifests."""
    from run_l2_phase4b_adaptive_mpc import _REQUIRED_UPSTREAM, _verify_upstream_inputs

    man_p = tmp_path / "freeze.json"
    with pytest.raises(RuntimeError, match="Missing required freeze manifest"):
        _verify_upstream_inputs(man_p, repo_root=tmp_path)
    assert _verify_upstream_inputs(man_p, repo_root=tmp_path, allow_missing_manifest=True) == {}

    files: dict[str, dict[str, object]] = {}
    for rel in _REQUIRED_UPSTREAM:
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        payload = f"ok:{rel}".encode()
        fp.write_bytes(payload)
        files[rel] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    man_p.write_text(json.dumps({"files": files}), encoding="utf-8")
    got = _verify_upstream_inputs(man_p, repo_root=tmp_path)
    assert set(got) == set(_REQUIRED_UPSTREAM)

    # (b) missing required entry
    bad_files = {k: v for k, v in files.items() if k != _REQUIRED_UPSTREAM[0]}
    man_p.write_text(json.dumps({"files": bad_files}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing required freeze manifest entry"):
        _verify_upstream_inputs(man_p, repo_root=tmp_path)
    # (c) missing file on disk
    (tmp_path / _REQUIRED_UPSTREAM[0]).unlink()
    man_p.write_text(json.dumps({"files": files}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Missing frozen upstream input file"):
        _verify_upstream_inputs(man_p, repo_root=tmp_path)
    (tmp_path / _REQUIRED_UPSTREAM[0]).write_bytes(f"ok:{_REQUIRED_UPSTREAM[0]}".encode())
    # (d) malformed hash / bytes
    for bad_meta in ({"bytes": 1, "sha256": "abc"}, {"bytes": True, "sha256": files[_REQUIRED_UPSTREAM[0]]["sha256"]}, {"bytes": 0, "sha256": files[_REQUIRED_UPSTREAM[0]]["sha256"]}):  # noqa: E501
        m2 = {**files, _REQUIRED_UPSTREAM[0]: bad_meta}
        man_p.write_text(json.dumps({"files": m2}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="Malformed"):
            _verify_upstream_inputs(man_p, repo_root=tmp_path)
    # (e) byte-count / SHA-256 mismatch
    (tmp_path / _REQUIRED_UPSTREAM[0]).write_bytes(b"tampered")
    man_p.write_text(json.dumps({"files": files}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Upstream mismatch"):
        _verify_upstream_inputs(man_p, repo_root=tmp_path)
    (tmp_path / _REQUIRED_UPSTREAM[0]).write_bytes(f"ok:{_REQUIRED_UPSTREAM[0]}".encode())
    # (f) path traversal entry
    man_p.write_text(json.dumps({"files": {**files, "../outside.json": {"bytes": 1, "sha256": "0" * 64}}}), encoding="utf-8")  # noqa: E501
    with pytest.raises(RuntimeError, match="escapes repo root"):
        _verify_upstream_inputs(man_p, repo_root=tmp_path)


def test_f12_masked_nan_and_inf_padding_does_not_contaminate_l2_eval() -> None:
    """F-12: NaN/Inf in inactive mask=False slots match zero-padded evaluate_l2_batch."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coh = load_l2_cohort("4_GBM", dev)
    d_zero = torch.tensor([[2.0, 2.0, 0.0, 0.0]], dtype=torch.float64, device=dev)
    d_bad = torch.tensor([[2.0, 2.0, float("nan"), float("inf")]], dtype=torch.float64, device=dev)
    t = torch.tensor([[0.0, 24.0, 48.0, 72.0]], dtype=torch.float64, device=dev)
    dr = torch.full((1, 4), 300.0, dtype=torch.float64, device=dev)
    m = torch.tensor([[True, True, False, False]], dtype=torch.bool, device=dev)
    e0, e1 = evaluate_l2_batch(d_zero, t, dr, m, coh), evaluate_l2_batch(d_bad, t, dr, m, coh)
    for attr in ("tcp_eot", "log10_n_surv", "max_oar_ntcp", "mean_oar_ntcp", "p_plus_indep", "ott_days"):  # noqa: E501
        v0, v1 = getattr(e0, attr), getattr(e1, attr)
        assert bool(torch.isfinite(v1).all()) and bool(torch.allclose(v0, v1, atol=1e-12, rtol=0.0))


def test_f13_mean_oar_ntcp_matches_patient_worst_oar_mean() -> None:
    """F-13: mean_oar_ntcp == mean-over-patients worst-OAR NTCP (not mean-over-organs max)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_l2_cohort("4_GBM", dev)
    s0, s1 = base.oar_specs[0], base.oar_specs[1]
    s_bins = {sp.organ_id: torch.tensor([[1.0] + [0.0] * 19, [0.05] + [0.0] * 19], dtype=torch.float64, device=dev) for sp in (s0, s1)}  # noqa: E501
    v_bins = {sp.organ_id: torch.tensor([[1.0] + [0.0] * 19, [1.0] + [0.0] * 19], dtype=torch.float64, device=dev) for sp in (s0, s1)}  # noqa: E501
    coh = replace(base, n_patients=2, patient_ids=("p0", "p1"), oar_specs=(s0, s1), s_bins=s_bins, v_bins=v_bins)  # noqa: E501
    d = torch.full((1, 30), 2.0, dtype=torch.float64, device=dev)
    t = torch.arange(30, dtype=torch.float64, device=dev).unsqueeze(0) * 24.0
    dr = torch.full((1, 30), 300.0, dtype=torch.float64, device=dev)
    m = torch.ones((1, 30), dtype=torch.bool, device=dev)
    ev = evaluate_l2_batch(d, t, dr, m, coh)
    org_max_mean = 0.5 * (ev.oar_ntcp_by_organ[s0.organ_id] + ev.oar_ntcp_by_organ[s1.organ_id])
    # Patient 0 gets high dose on both organs; patient 1 gets 5% -> pat_max mean << org_max mean.
    assert float(ev.mean_oar_ntcp.item()) < float(org_max_mean.item()) - 0.1
    assert torch.isclose(ev.mean_oar_ntcp, 0.5 * ev.max_oar_ntcp, atol=1e-2)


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


def test_f14_synthetic_borderline_schedule_markov_vs_nd2() -> None:
    """F-14 (CI-safe): Markov Q_eff > n*d^2 (+1.3524% at 3.5 h) flips borderline DVH."""
    from rfie.level2.l2_cohorts import _std_markov_qeff
    from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda

    dev = torch.device("cpu")
    n_std, d_std, t_half_h = 35, 2.0, 3.5
    rho, m_val, td50, n_val = 2.0, 0.175, 66.5, 0.05
    d_tot_nd2 = torch.tensor([[n_std * d_std]], dtype=torch.float64, device=dev)
    q_eff_nd2 = torch.tensor([n_std * d_std * d_std], dtype=torch.float64, device=dev)
    d_tot_mk, q_eff_mk = _std_markov_qeff(n_std, d_std, t_half_h, dev)
    rel_pct = (float(q_eff_mk.item()) / float(q_eff_nd2.item()) - 1.0) * 100.0
    assert float(q_eff_mk.item()) > float(q_eff_nd2.item())
    assert abs(rel_pct - 1.3524) < 1e-3

    # Tune uniform DVH scale so spinal-cord NTCP crosses tau=0.01 between nd2 and Markov.
    lo, hi = 0.5, 1.0
    vt = torch.tensor([[1.0] + [0.0] * 19], dtype=torch.float64, device=dev)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        st = torch.tensor([[mid] + [0.0] * 19], dtype=torch.float64, device=dev)
        nt_old, _, _ = eval_lkb_from_qeff_cuda(d_tot_nd2, q_eff_nd2, st, vt, td50, m_val, n_val, rho)  # noqa: E501
        if float(nt_old.item()) < 0.00999:
            lo = mid
        else:
            hi = mid
    st_b = torch.tensor([[0.5 * (lo + hi)] + [0.0] * 19], dtype=torch.float64, device=dev)
    nt_old, _, _ = eval_lkb_from_qeff_cuda(d_tot_nd2, q_eff_nd2, st_b, vt, td50, m_val, n_val, rho)
    nt_new, _, _ = eval_lkb_from_qeff_cuda(d_tot_mk, q_eff_mk, st_b, vt, td50, m_val, n_val, rho)
    assert float(nt_old.item()) <= 0.01
    assert float(nt_new.item()) > 0.01


@pytest.mark.skipif(
    not (
        (REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet").is_file()
        and (REPO_ROOT / "data" / "processed" / "level2" / "portpy_nsclc_20bin_dvhs.parquet").is_file()  # noqa: E501
        and (REPO_ROOT / "data" / "processed" / "level2" / "portpy_prostate_20bin_dvhs.parquet").is_file()  # noqa: E501
    ),
    reason="Requires gitignored local OpenKBP and PortPy processed parquets",
)
def test_f14_baseline_filter_matches_markov_standard_evaluator() -> None:
    """F-14: All 5 clinical configs match weekday Markov baseline filter & IDs (< 1e-12)."""
    from l2_audit_f14_baseline_invariance import run_audit
    from rfie.level2.l2_cohorts import _std_markov_qeff
    from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aud = run_audit(device=dev, write_outputs=False)
    assert aud["any_membership_flip"] is False
    for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE"):  # noqa: E501
        csum = aud["cohorts"][cid]
        assert csum["added_ids"] == [] and csum["removed_ids"] == []
        assert csum["before_count"] == csum["after_count"]
        coh = load_l2_cohort(cid, dev)
        assert coh.n_patients == csum["after_count"]
        d_t = torch.full((1, coh.n_std), coh.d_std_gy, dtype=torch.float64, device=dev)
        t_t = torch.tensor([[float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(coh.n_std)]], dtype=torch.float64, device=dev)  # noqa: E501
        dr_t = torch.full((1, coh.n_std), 360.0, dtype=torch.float64, device=dev)
        m_t = torch.ones((1, coh.n_std), dtype=torch.bool, device=dev)
        ev = evaluate_l2_batch(d_t, t_t, dr_t, m_t, coh)
        for sp in coh.oar_specs:
            if sp.model_family != "LKB":
                continue
            d_tot_t, q_eff_t = _std_markov_qeff(coh.n_std, coh.d_std_gy, sp.t_half_o_h, dev)
            nt, _, _ = eval_lkb_from_qeff_cuda(
                d_tot_t.unsqueeze(-1), q_eff_t,
                coh.s_bins[sp.organ_id].unsqueeze(0), coh.v_bins[sp.organ_id].unsqueeze(0),
                float(sp.td50_gy or 1.0), float(sp.m_val or 0.1), float(sp.n_val or 1.0), float(sp.rho_o_gy),  # noqa: E501
            )
            assert float((nt.amax(dim=1) - ev.oar_ntcp_by_organ[sp.organ_id]).abs().max().item()) < 1e-12  # noqa: E501


def test_a01_validate_f14_inputs_modes_and_negative_cases(tmp_path: Path) -> None:
    """A-01: Enforce exact 5 canonical F-14 input paths, hash parity, missing & path guards."""
    from l2_freeze_helpers import (
        REQUIRED_F14_COHORTS,
        REQUIRED_F14_INPUT_PATHS,
        validate_f14_invariance_csv,
    )

    csv_p = tmp_path / "f14.csv"
    lines = ["cohort_id,patient_id,old_worst_oar_ntcp,new_worst_oar_ntcp,abs_ntcp_diff,old_eligible,new_eligible,membership_flipped"]  # noqa: E501
    for cid in REQUIRED_F14_COHORTS:
        lines.append(f"{cid},p1,0.01,0.01,0.0,True,True,False")
    csv_raw = ("\n".join(lines) + "\n").encode("utf-8")
    csv_p.write_bytes(csv_raw)
    valid_map: dict[str, dict[str, object]] = {}
    sorted_req = sorted(REQUIRED_F14_INPUT_PATHS)
    for rel in sorted_req:
        ip = tmp_path / rel
        ip.parent.mkdir(parents=True, exist_ok=True)
        payload = f"data:{rel}".encode()
        ip.write_bytes(payload)
        valid_map[rel] = {
            "path": rel, "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def _write_audit(in_map: dict[str, dict[str, object]]) -> Path:
        ap = tmp_path / "audit.json"
        ap.write_text(json.dumps({
            "candidate_comparison_csv": {
                "path": "f14.csv", "bytes": len(csv_raw),
                "sha256": hashlib.sha256(csv_raw).hexdigest(), "row_count": 5,
            },
            "input_file_hashes": in_map,
            "cohorts": {
                c: {"n_candidates_evaluated": 1, "before_count": 1, "after_count": 1}
                for c in REQUIRED_F14_COHORTS
            },
        }), encoding="utf-8")
        return ap

    ok, info = validate_f14_invariance_csv(_write_audit(valid_map), tmp_path, require_inputs=True)
    assert ok is True and info["status"] == "INPUTS_AND_OUTPUTS_VERIFIED"
    assert info["input_hashes_verified_count"] == 5

    # Exact 5-path enforcement: 0, 1, 4, 6 entries and substituted path all fail.
    sub_map = {k: v for k, v in valid_map.items() if k != sorted_req[0]}
    sub_map["wrong/path.bin"] = valid_map[sorted_req[0]]
    extra_map = {**valid_map, "extra/file.bin": {"path": "extra/file.bin", "bytes": 1, "sha256": "0" * 64}}  # noqa: E501
    for bad_map in ({}, {sorted_req[0]: valid_map[sorted_req[0]]}, {k: valid_map[k] for k in sorted_req[:4]}, extra_map, sub_map):  # noqa: E501
        ok, info = validate_f14_invariance_csv(_write_audit(bad_map), tmp_path, require_inputs=False)  # noqa: E501
        assert ok is False and info["status"] == "VERIFICATION_FAILED"

    # (a) missing source input with require_inputs=True fails
    tgt = tmp_path / sorted_req[0]
    orig_bytes = tgt.read_bytes()
    tgt.unlink()
    ok, info = validate_f14_invariance_csv(_write_audit(valid_map), tmp_path, require_inputs=True)
    assert ok is False and info["status"] == "MISSING_INPUTS"
    assert info["missing_inputs"] == [sorted_req[0]]
    # (b) missing source input with require_inputs=False returns FROZEN_OUTPUT_ONLY_INPUTS_ABSENT
    ok, info = validate_f14_invariance_csv(_write_audit(valid_map), tmp_path, require_inputs=False)
    assert ok is True and info["status"] == "FROZEN_OUTPUT_ONLY_INPUTS_ABSENT"
    assert info["missing_inputs"] == [sorted_req[0]]
    # (c) modified 1-byte source input fails in BOTH modes
    tgt.write_bytes(orig_bytes[:-1] + b"X")
    for req in (True, False):
        ap = _write_audit(valid_map)
        ok, info = validate_f14_invariance_csv(ap, tmp_path, require_inputs=req)
        assert ok is False and info["status"] == "VERIFICATION_FAILED"
        assert info["mismatched_inputs"] == [sorted_req[0]]
    # (d) path-escaping input fails in BOTH modes
    esc_map = {**valid_map, sorted_req[0]: {"path": "../outside.bin", "bytes": 6, "sha256": "0" * 64}}  # noqa: E501
    for req in (True, False):
        ok, info = validate_f14_invariance_csv(_write_audit(esc_map), tmp_path, require_inputs=req)
        assert ok is False and info["status"] == "VERIFICATION_FAILED"
        assert info["input_escapes"] == ["../outside.bin"]


def test_a02_freeze_provenance_hashes_detect_mutations(tmp_path: Path) -> None:
    """A-02: Mutating f14_audit, signoff_addendum, or requirements-lock fails check."""
    from l2_freeze_helpers import verify_freeze_provenance_hashes

    specs = {
        "f14_audit": ("audits/f14.json", b'{"ok":true}\n'),
        "f14_candidate_csv": ("audits/f14.csv", b"a,b\n1,2\n"),
        "signoff_addendum": ("audits/signoff.json", b'{"signed":true}\n'),
    }
    prov: dict[str, object] = {}
    for key, (rel, raw) in specs.items():
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(raw)
        prov[key] = {"path": rel, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    req_raw = b"numpy==2.0.0\n"
    (tmp_path / "requirements-lock.txt").write_bytes(req_raw)
    prov["requirements_lock_sha256"] = hashlib.sha256(req_raw).hexdigest()
    man: dict[str, object] = {"provenance": prov}

    ok, bad = verify_freeze_provenance_hashes(man, tmp_path)
    assert ok is True and bad == []

    for rel, raw in (
        ("audits/f14.json", b'{"ok":true}\n'),
        ("audits/signoff.json", b'{"signed":true}\n'),
        ("requirements-lock.txt", req_raw),
    ):
        fp = tmp_path / rel
        fp.write_bytes(raw + b"X")
        ok, bad = verify_freeze_provenance_hashes(man, tmp_path)
        assert ok is False and bad
        fp.write_bytes(raw)


def test_a05_classify_git_tracking_distinguishes_tracked_ignored_untracked(tmp_path: Path) -> None:
    """A-05/A-03: classify_git_tracking checks HEAD tree (staged-only is NOT tracked)."""
    import subprocess

    from l2_freeze_helpers import classify_git_tracking

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("ignored.bin\n", encoding="utf-8")
    (tmp_path / "tracked.txt").write_text("ok\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "tracked.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "ignored.bin").write_bytes(b"bin")
    (tmp_path / "untracked.txt").write_text("u\n", encoding="utf-8")
    (tmp_path / "staged_only.txt").write_text("s\n", encoding="utf-8")
    subprocess.run(["git", "add", "staged_only.txt"], cwd=tmp_path, check=True)
    tracked, ignored, other = classify_git_tracking(
        ["tracked.txt", "ignored.bin", "untracked.txt", "staged_only.txt", "missing.txt"],
        tmp_path,
    )
    assert tracked == ["tracked.txt"]
    assert ignored == ["ignored.bin"]
    assert other == ["missing.txt", "staged_only.txt", "untracked.txt"]


def test_a06_release_archive_rejects_processed_data_prefix() -> None:
    """A-06: check_archive_members flags data/processed/, raw/, vault/ and nested .git/."""
    from verify_release_reproducibility import check_archive_members

    assert check_archive_members(["src/rfie/__init__.py", ".gitignore", ".github/workflows/ci.yml"]) == []  # noqa: E501
    bad = check_archive_members(["src/rfie/__init__.py", "data/processed/x.parquet"])
    assert bad == ["data/processed/x.parquet"]
    bad2 = check_archive_members(["data/raw/a.bin", "data/vault/b.pq", "sub/.git/HEAD"])
    assert bad2 == ["data/raw/a.bin", "data/vault/b.pq", "sub/.git/HEAD"]
