"""v2.0.4 Phase 10 behavioural verification tests (M-01, M-03, M-05)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from rfie.config import REPO_ROOT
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
    pydicom.dcmwrite(str(dcm_path), ds, write_like_original=False)

    res = audit_cached_portpy_dicoms(tmp_path)
    assert res["total_dicoms_audited"] == 1
    assert res["failure_count"] == 1
    assert res["valid_count"] == 0
    assert res["ct_meta_missing_count"] == 1
    assert res["ct_bbox_verified_count"] == 0
    assert "MISSING_CT_METADATA" in res["failures"].values()
