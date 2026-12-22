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
        pairing_mode = "PORTPY_H5_CT_WITHOUT_UID_VERIFIED_BY_BBOX_GE_99PCT"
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


def audit_cached_portpy_dicoms(raw_dir: Path | None = None) -> dict[str, Any]:
    """Fast read-only header/orientation/GFOV audit across all cached PortPy RTDOSE DICOMs."""
    rdir = raw_dir or (REPO_ROOT / "data" / "raw" / "portpy_selected")
    dcms = sorted(rdir.rglob("*.dcm")) if rdir.exists() else []
    fails: dict[str, str] = {}
    modes: dict[str, int] = {}
    pairing_modes: dict[str, int] = {}
    non_empty_for_count = 0
    rev_count = 0
    non_axial_count = 0
    for p in dcms:
        vd, err = load_validated_rtdose(p, allow_external_h5_ct_without_for_uid=True)
        if err is not None or vd is None:
            fails[str(p.relative_to(rdir)).replace("\\", "/")] = str(err)
            continue
        if vd.frame_of_ref_uid:
            non_empty_for_count += 1
        modes[vd.gfov_mode] = modes.get(vd.gfov_mode, 0) + 1
        pairing_modes[vd.for_uid_pairing_mode] = pairing_modes.get(vd.for_uid_pairing_mode, 0) + 1
        if vd.reversed_slices:
            rev_count += 1
        if not (
            np.allclose(vd.row_dir, [1.0, 0.0, 0.0], atol=1e-3)
            and np.allclose(vd.col_dir, [0.0, 1.0, 0.0], atol=1e-3)
        ):
            non_axial_count += 1
    out = {
        "total_dicoms_audited": len(dcms),
        "valid_count": len(dcms) - len(fails),
        "failure_count": len(fails),
        "non_empty_frame_of_ref_uid_count": non_empty_for_count,
        "for_uid_pairing_modes": pairing_modes,
        "gfov_modes": modes,
        "reversed_slice_count": rev_count,
        "non_identity_iop_count": non_axial_count,
        "failures": fails,
    }
    return out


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
