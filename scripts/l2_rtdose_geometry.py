"""Standards-compliant DICOM RTDOSE validation & orientation-aware 3D interpolation (M-01).

Validates DoseUnits == 'GY', positive DoseGridScaling (no default 1.0), FrameOfReferenceUID,
full ImageOrientationPatient (IOP) 3D patient-to-grid transform, DICOM C.8.8.3.2 relative vs
legacy absolute-z GridFrameOffsetVector (GFOV), reversed slice order, and out-of-grid coverage.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from scipy.interpolate import RegularGridInterpolator

from rfie.config import REPO_ROOT


@dataclass(frozen=True)
class ValidatedRtDose:
    """Validated orientation-aware RTDOSE volume ready for 3D patient-space sampling."""

    interpolator: RegularGridInterpolator
    row_dir: np.ndarray
    col_dir: np.ndarray
    slice_dir: np.ndarray
    ipp: np.ndarray
    s_coords: np.ndarray
    y_coords: np.ndarray
    x_coords: np.ndarray
    gfov_mode: str
    reversed_slices: bool
    dose_units: str
    dose_grid_scaling: float
    frame_of_ref_uid: str | None
    for_uid_pairing_mode: str


def load_validated_rtdose(
    dcm_path: Path | Any,
    *,
    expected_frame_of_ref_uid: str | None = None,
    allow_external_h5_ct_without_for_uid: bool = False,
) -> tuple[ValidatedRtDose | None, str | None]:
    """Validate and construct an orientation-aware RTDOSE interpolator."""
    ds = pydicom.dcmread(str(dcm_path)) if isinstance(dcm_path, (str, Path)) else dcm_path

    units = str(getattr(ds, "DoseUnits", "") or "").strip().upper()
    if units != "GY":
        return None, f"invalid_dose_units_{units or 'MISSING'}"

    if not hasattr(ds, "DoseGridScaling"):
        return None, "missing_dose_grid_scaling"
    try:
        scaling = float(ds.DoseGridScaling)
    except (TypeError, ValueError):
        return None, "invalid_dose_grid_scaling"
    if not np.isfinite(scaling) or scaling <= 0.0:
        return None, "non_positive_dose_grid_scaling"

    for_uid_raw = getattr(ds, "FrameOfReferenceUID", None)
    for_uid = str(for_uid_raw).strip() if for_uid_raw is not None and str(for_uid_raw).strip() else None  # noqa: E501
    if not for_uid:
        return None, "missing_frame_of_reference_uid"
    exp_uid = expected_frame_of_ref_uid.strip() if expected_frame_of_ref_uid and expected_frame_of_ref_uid.strip() else None  # noqa: E501
    if exp_uid is not None:
        if for_uid != exp_uid:
            return None, "frame_of_reference_uid_mismatch"
        pairing_mode = "STRICT_MATCHED_FOR_UID"
    elif allow_external_h5_ct_without_for_uid:
        pairing_mode = "PORTPY_H5_CT_UID_ABSENT_PENDING_GEOMETRY_CHECK"
    else:
        return None, "missing_expected_frame_of_reference_uid"

    if not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "PixelSpacing"):
        return None, "missing_spatial_tags"
    try:
        ipp = np.asarray([float(v) for v in ds.ImagePositionPatient], dtype=np.float64)
        ps = np.asarray([float(v) for v in ds.PixelSpacing], dtype=np.float64)
    except (TypeError, ValueError):
        return None, "invalid_ipp_or_pixel_spacing"
    if (
        ipp.shape != (3,)
        or ps.shape != (2,)
        or not np.all(np.isfinite(ipp))
        or not np.all(np.isfinite(ps))
        or np.any(ps <= 0.0)
    ):
        return None, "invalid_ipp_or_pixel_spacing"

    iop_raw = getattr(ds, "ImageOrientationPatient", None)
    if iop_raw is None:
        return None, "missing_iop"
    try:
        iop = np.asarray([float(v) for v in iop_raw], dtype=np.float64)
    except (TypeError, ValueError):
        return None, "invalid_iop"
    if iop.shape != (6,) or not np.all(np.isfinite(iop)):
        return None, "invalid_iop"
    row_dir = iop[:3]
    col_dir = iop[3:]
    if abs(np.linalg.norm(row_dir) - 1.0) > 1e-3 or abs(np.linalg.norm(col_dir) - 1.0) > 1e-3:
        return None, "non_unit_iop"
    if abs(float(np.dot(row_dir, col_dir))) > 1e-3:
        return None, "non_orthogonal_iop"
    row_dir = row_dir / np.linalg.norm(row_dir)
    col_dir = col_dir / np.linalg.norm(col_dir)
    slice_dir = np.cross(row_dir, col_dir)
    slice_dir = slice_dir / np.linalg.norm(slice_dir)

    dose_arr = ds.pixel_array.astype(np.float64) * scaling
    if dose_arr.ndim == 2:
        dose_arr = dose_arr[None, :, :]
    if dose_arr.ndim != 3 or not np.all(np.isfinite(dose_arr)) or float(np.min(dose_arr)) < -1e-6:
        return None, "invalid_dose_values"
    dose_arr = np.maximum(dose_arr, 0.0)

    n_frames = dose_arr.shape[0]
    if hasattr(ds, "GridFrameOffsetVector"):
        gfov = np.asarray(ds.GridFrameOffsetVector, dtype=np.float64).reshape(-1)
    elif n_frames == 1:
        gfov = np.array([0.0], dtype=np.float64)
    else:
        return None, "missing_gfov"
    if gfov.size != n_frames or not np.all(np.isfinite(gfov)):
        return None, "gfov_length_or_nan_mismatch"

    s0 = float(np.dot(ipp, slice_dir))
    is_identity_axial = (
        np.allclose(row_dir, [1.0, 0.0, 0.0], atol=1e-3)
        and np.allclose(col_dir, [0.0, 1.0, 0.0], atol=1e-3)
    )
    if abs(float(gfov[0])) <= 1e-6:
        gfov_mode = "RELATIVE_OFFSET"
        s_coords = s0 + gfov
    elif is_identity_axial and abs(float(gfov[0]) - float(ipp[2])) <= 1e-3:
        gfov_mode = "LEGACY_ABSOLUTE_Z"
        s_coords = gfov.copy()
    else:
        return None, "ambiguous_gfov_encoding"

    if n_frames > 1:
        diffs = np.diff(s_coords)
        if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
            return None, "non_monotonic_slice_coords"
    reversed_slices = bool(n_frames > 1 and s_coords[1] < s_coords[0])
    if reversed_slices:
        s_coords = s_coords[::-1]
        dose_arr = dose_arr[::-1, :, :]

    # Local coordinates in (slice, row=col_dir, col=row_dir) basis anchored at IPP.
    y_coords = np.arange(dose_arr.shape[1], dtype=np.float64) * float(ps[0])
    x_coords = np.arange(dose_arr.shape[2], dtype=np.float64) * float(ps[1])
    interp = RegularGridInterpolator(
        (s_coords, y_coords, x_coords), dose_arr, bounds_error=False, fill_value=np.nan
    )
    return ValidatedRtDose(
        interpolator=interp, row_dir=row_dir, col_dir=col_dir, slice_dir=slice_dir,
        ipp=ipp, s_coords=s_coords, y_coords=y_coords, x_coords=x_coords,
        gfov_mode=gfov_mode, reversed_slices=reversed_slices,
        dose_units=units, dose_grid_scaling=scaling, frame_of_ref_uid=for_uid,
        for_uid_pairing_mode=pairing_mode,
    ), None


def sample_rtdose_patient_points(
    vd: ValidatedRtDose, pts_xyz: np.ndarray
) -> tuple[np.ndarray, float]:
    """Transform [N, 3] patient (x,y,z) mm into oriented dose grid & return (doses, oog_frac)."""
    if pts_xyz.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    rel = pts_xyz - vd.ipp[None, :]
    q = np.empty_like(rel)
    q[:, 0] = pts_xyz @ vd.slice_dir
    q[:, 1] = rel @ vd.col_dir
    q[:, 2] = rel @ vd.row_dir
    vals = np.asarray(vd.interpolator(q), dtype=np.float64)
    oog_mask = ~np.isfinite(vals)
    oog_frac = float(np.mean(oog_mask))
    return vals[~oog_mask], oog_frac


def _bbox_corners_minmax(
    origin: np.ndarray, axes_rows: np.ndarray, extents: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact axis-aligned [min_xyz, max_xyz] mm from 8 corners of an oriented 3D box."""
    signs = np.array([[i, j, k] for i in (0.0, 1.0) for j in (0.0, 1.0) for k in (0.0, 1.0)])
    pts = origin[None, :] + (signs * extents[None, :]) @ axes_rows
    return np.min(pts, axis=0), np.max(pts, axis=0)


def verify_ct_h5_to_rtdose_bbox(
    vd: ValidatedRtDose,
    ct_meta: dict[str, Any],
    structure_coords_mm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute real 3D CT-vs-RTDOSE physical bounding-box overlap & optional ROI containment."""
    dir_raw = ct_meta.get("direction")
    if dir_raw is None:
        return {"bbox_overlap_ok": False, "error": "missing_ct_direction"}
    dir_arr = np.asarray([float(v) for v in dir_raw], dtype=np.float64)
    if dir_arr.shape != (9,) or not np.all(np.isfinite(dir_arr)):
        return {"bbox_overlap_ok": False, "error": "invalid_ct_direction"}
    ct_orig = np.asarray([float(v) for v in ct_meta["origin_xyz_mm"]], dtype=np.float64)
    ct_res = np.asarray([float(v) for v in ct_meta["resolution_xyz_mm"]], dtype=np.float64)
    ct_sz = np.asarray([float(v) for v in ct_meta["size_xyz_mm"]], dtype=np.float64)
    if not (np.all(np.isfinite(ct_orig)) and np.all(ct_res > 0) and np.all(ct_sz > 0)):
        return {"bbox_overlap_ok": False, "error": "invalid_ct_spatial_meta"}
    ct_ext = np.maximum(ct_sz - 1.0, 0.0) * ct_res
    ct_min, ct_max = _bbox_corners_minmax(ct_orig, dir_arr.reshape(3, 3).T, ct_ext)

    d_orig = vd.ipp + (float(vd.s_coords[0]) - float(np.dot(vd.ipp, vd.slice_dir))) * vd.slice_dir
    d_ext = np.array([
        float(vd.x_coords[-1] - vd.x_coords[0]),
        float(vd.y_coords[-1] - vd.y_coords[0]),
        float(vd.s_coords[-1] - vd.s_coords[0]),
    ], dtype=np.float64)
    d_min, d_max = _bbox_corners_minmax(d_orig, np.vstack([vd.row_dir, vd.col_dir, vd.slice_dir]), d_ext)  # noqa: E501

    ov_min, ov_max = np.maximum(ct_min, d_min), np.minimum(ct_max, d_max)
    ov_len = np.maximum(ov_max - ov_min, 0.0)
    ov_vol = float(np.prod(ov_len))
    d_vol = max(float(np.prod(np.maximum(d_max - d_min, 1e-6))), 1e-6)
    ct_vol = max(float(np.prod(np.maximum(ct_max - ct_min, 1e-6))), 1e-6)
    d_in_ct = ov_vol / d_vol
    ct_in_d = ov_vol / ct_vol
    roi_frac: float | None = None
    roi_ok = True
    if structure_coords_mm is not None and structure_coords_mm.shape[0] > 0:
        _, oog = sample_rtdose_patient_points(vd, structure_coords_mm)
        roi_frac = 1.0 - oog
        roi_ok = roi_frac >= 0.99
    bbox_ok = bool(d_in_ct >= 0.50 and ov_vol > 0.0 and roi_ok)
    mode = (
        ("PORTPY_H5_CT_UID_ABSENT_BBOX_AND_ROI_GE_99PCT" if roi_frac is not None else "PORTPY_H5_CT_UID_ABSENT_BBOX_OVERLAP_VERIFIED")  # noqa: E501
        if bbox_ok else "PORTPY_H5_CT_BBOX_CHECK_FAILED"
    )
    return {
        "bbox_overlap_ok": bbox_ok, "pairing_status": mode,
        "ct_bbox_min_mm": [round(float(x), 2) for x in ct_min],
        "ct_bbox_max_mm": [round(float(x), 2) for x in ct_max],
        "rtdose_bbox_min_mm": [round(float(x), 2) for x in d_min],
        "rtdose_bbox_max_mm": [round(float(x), 2) for x in d_max],
        "dose_inside_ct_bbox_frac": round(d_in_ct, 6),
        "ct_inside_dose_bbox_frac": round(ct_in_d, 6),
        "roi_voxel_containment_frac": round(roi_frac, 6) if roi_frac is not None else None,
    }


def audit_cached_portpy_dicoms(raw_dir: Path | None = None) -> dict[str, Any]:
    """Read-only header, orientation, GFOV & REAL 3D CT-vs-RTDOSE bbox audit (M-01)."""
    rdir = raw_dir or (REPO_ROOT / "data" / "raw" / "portpy_selected")
    dcms = sorted(rdir.rglob("*.dcm")) if rdir.exists() else []
    fails: dict[str, str] = {}
    modes: dict[str, int] = {}
    pairing_modes: dict[str, int] = {}
    per_pat: list[dict[str, Any]] = []
    d_in_ct_vals: list[float] = []
    non_empty_for_count = ct_verified = ct_missing = rev_count = non_axial_count = 0
    for p in dcms:
        rel_k = str(p.relative_to(rdir)).replace("\\", "/")
        vd, err = load_validated_rtdose(p, allow_external_h5_ct_without_for_uid=True)
        if err is not None or vd is None:
            fails[rel_k] = str(err)
            continue
        if vd.frame_of_ref_uid:
            non_empty_for_count += 1
        modes[vd.gfov_mode] = modes.get(vd.gfov_mode, 0) + 1
        if vd.reversed_slices:
            rev_count += 1
        if not (np.allclose(vd.row_dir, [1.0, 0.0, 0.0], atol=1e-3) and np.allclose(vd.col_dir, [0.0, 1.0, 0.0], atol=1e-3)):  # noqa: E501
            non_axial_count += 1
        ct_p = p.parent.parent / "CT_MetaData.json"
        if not ct_p.is_file():
            ct_missing += 1
            fails[rel_k] = "MISSING_CT_METADATA"
            pairing_modes["MISSING_CT_METADATA"] = pairing_modes.get("MISSING_CT_METADATA", 0) + 1
            continue
        bb = verify_ct_h5_to_rtdose_bbox(vd, json.loads(ct_p.read_text(encoding="utf-8")))
        if not bb["bbox_overlap_ok"]:
            fails[rel_k] = f"bbox_overlap_failed_{bb.get('dose_inside_ct_bbox_frac', bb.get('error'))}"  # noqa: E501
            continue
        ct_verified += 1
        d_in_ct_vals.append(float(bb["dose_inside_ct_bbox_frac"]))
        pm = str(bb["pairing_status"])
        pairing_modes[pm] = pairing_modes.get(pm, 0) + 1
        per_pat.append({"patient_id": p.parent.parent.name, "dose_inside_ct_bbox_frac": bb["dose_inside_ct_bbox_frac"], "ct_inside_dose_bbox_frac": bb["ct_inside_dose_bbox_frac"], "ct_bbox_min_mm": bb["ct_bbox_min_mm"], "ct_bbox_max_mm": bb["ct_bbox_max_mm"], "rtdose_bbox_min_mm": bb["rtdose_bbox_min_mm"], "rtdose_bbox_max_mm": bb["rtdose_bbox_max_mm"]})  # noqa: E501
    roi_ge99_n: int | None = None
    ing_aud = REPO_ROOT / "audits" / "level2" / "l2_phase1_ingestion_audit.json"
    if ing_aud.is_file():
        sites_i = json.loads(ing_aud.read_text(encoding="utf-8")).get("sites", {})
        roi_ge99_n = int(sites_i.get("NSCLC", {}).get("ingested_count", 0)) + int(sites_i.get("PROSTATE", {}).get("ingested_count", 0))  # noqa: E501
    return {
        "total_dicoms_audited": len(dcms), "valid_count": len(dcms) - len(fails),
        "failure_count": len(fails), "non_empty_frame_of_ref_uid_count": non_empty_for_count,
        "ct_bbox_verified_count": ct_verified, "ct_meta_missing_count": ct_missing,
        "ingested_complete_oar_roi_ge_99pct_count": roi_ge99_n,
        "min_dose_inside_ct_bbox_frac": round(min(d_in_ct_vals), 6) if d_in_ct_vals else None,
        "median_dose_inside_ct_bbox_frac": round(float(np.median(d_in_ct_vals)), 6) if d_in_ct_vals else None,  # noqa: E501
        "for_uid_pairing_modes": pairing_modes, "gfov_modes": modes,
        "reversed_slice_count": rev_count, "non_identity_iop_count": non_axial_count,
        "failures": fails, "per_patient_bbox_audit": per_pat,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-cache", action="store_true")
    args = ap.parse_args()
    if args.audit_cache:
        res = audit_cached_portpy_dicoms()
        out_p = REPO_ROOT / "audits" / "level2" / "l2_dicom_geometry_validation_audit.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0 if res["failure_count"] == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
