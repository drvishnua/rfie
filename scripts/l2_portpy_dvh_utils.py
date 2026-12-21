"""Helpers for Level 2 PortPy.AI coordinate-aligned DVH extraction and S_std NTCP audit."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from l2_rtdose_geometry import ValidatedRtDose, sample_rtdose_patient_points
from rfie.physics.ntcp_cuda import (
    OarModelSpec,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
)

N_BINS = 20


def sha256_file(path: Path) -> str:
    """Compute raw-byte SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_mask_doses(
    mask_ds: Any,
    vd: ValidatedRtDose,
    ox: float,
    oy: float,
    oz: float,
    rx: float,
    ry: float,
    rz: float,
) -> tuple[np.ndarray, float]:
    """Evaluate oriented 3D RTDOSE on mask voxels slice-by-slice, returning (doses, oog_frac)."""
    chunks: list[np.ndarray] = []
    tot_vox = 0
    oog_vox = 0
    for iz in range(mask_ds.shape[0]):
        iy, ix = np.where(mask_ds[iz] > 0)
        if iy.size == 0:
            continue
        pts = np.empty((iy.size, 3), dtype=np.float64)
        pts[:, 0] = ox + ix * rx
        pts[:, 1] = oy + iy * ry
        pts[:, 2] = oz + iz * rz
        vals, oog_f = sample_rtdose_patient_points(vd, pts)
        tot_vox += int(iy.size)
        oog_vox += round(oog_f * int(iy.size))
        if vals.size > 0:
            chunks.append(vals)
    doses = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
    return doses, (float(oog_vox) / max(tot_vox, 1))


def bin_20_dvh(s_vals: np.ndarray) -> tuple[list[float], list[float]]:
    """Extract normalized 20-bin differential DVH (s_Ok midpoints, v_Ok summing to 1.0)."""
    s_max = max(1.0, float(np.max(s_vals)))
    edges = np.linspace(0.0, s_max, N_BINS + 1, dtype=np.float64)
    counts, _ = np.histogram(s_vals, bins=edges)
    tot = float(np.sum(counts))
    if tot <= 0.0:
        raise ValueError("Empty DVH histogram")
    return (0.5 * (edges[:-1] + edges[1:])).tolist(), (counts / tot).tolist()


def find_entry(
    entries: dict[str, dict[str, Any]], candidates: tuple[str, ...]
) -> dict[str, Any] | None:
    """Return first matching structure metadata entry by uppercase name."""
    for c in candidates:
        if c in entries:
            return entries[c]
    return None


def eval_oar_ntcp_std(
    spec: OarModelSpec, s_ok: list[float], v_ok: list[float], n_fx: int, d_fx: float
) -> float:
    """Evaluate baseline S_std NTCP via single-owner src/rfie/physics/ntcp_cuda functions."""
    s_t = torch.tensor(s_ok, dtype=torch.float64).unsqueeze(0)
    v_t = torch.tensor(v_ok, dtype=torch.float64).unsqueeze(0)
    if spec.model_family == "LKB":
        d_tot = torch.tensor([[n_fx * d_fx]], dtype=torch.float64)
        q_eff = torch.tensor([n_fx * d_fx * d_fx], dtype=torch.float64)
        ntcp, _, _ = eval_lkb_from_qeff_cuda(
            d_tot, q_eff, s_t, v_t,
            float(spec.td50_gy or 1.0), float(spec.m_val or 0.1),
            float(spec.n_val or 1.0), float(spec.rho_o_gy),
        )
        return float(ntcp.item())
    d_mat = torch.full((1, n_fx), d_fx, dtype=torch.float64)
    ntcp_h = eval_huang_logistic_cuda(
        d_mat, s_t, v_t, con_chemo=1.0,
        intercept=float(spec.logistic_intercept or -3.13),
        beta_med=float(spec.logistic_beta1 or 0.0688),
        beta_chemo=float(spec.logistic_beta2 or 1.50),
    )
    return float(ntcp_h.item())


def build_dvh_and_audit_rows(
    pat: str,
    site: str,
    d_ptv_med: float,
    body_vol_cc: float,
    mbd_gy: float,
    mld_gy: float | None,
    mhd_gy: float | None,
    oars: dict[str, np.ndarray],
    dose_file: str,
    spec_lookup: dict[tuple[str, str], OarModelSpec],
    *,
    ptv_d95_gy: float | None = None,
    out_of_grid_voxel_frac: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 20-bin DVH rows & S_std feasibility summary (explicit None for optional fields)."""
    dvh_rows: list[dict[str, Any]] = []
    ntcp_map: dict[str, float] = {}
    for oid, d_vals in oars.items():
        s_ok, v_ok = bin_20_dvh(d_vals / d_ptv_med)
        dvh_rows.append({
            "patient_id": pat, "site": site, "organ_id": oid,
            "d_ptv_median_gy": round(d_ptv_med, 4),
            "ptv_d95_gy": round(ptv_d95_gy, 4) if ptv_d95_gy is not None else None,
            "body_volume_cc": round(body_vol_cc, 2),
            "mean_body_dose_ratio": round(mbd_gy / d_ptv_med, 6),
            "mean_lung_dose_ratio": round(mld_gy / d_ptv_med, 6) if mld_gy is not None else None,
            "mean_heart_dose_ratio": round(mhd_gy / d_ptv_med, 6) if mhd_gy is not None else None,
            "mean_oar_dose_ratio": round(float(np.mean(d_vals)) / d_ptv_med, 6),
            "out_of_grid_voxel_frac": round(out_of_grid_voxel_frac, 6),
            "s_Ok": s_ok, "v_Ok": v_ok, "dose_file": dose_file,
        })
        if site == "NSCLC":
            ntcp_map[oid] = eval_oar_ntcp_std(spec_lookup[("NSCLC", oid)], s_ok, v_ok, 30, 2.0)
        else:
            ntcp_map[oid] = eval_oar_ntcp_std(spec_lookup[("PROSTATE", oid)], s_ok, v_ok, 39, 2.0)

    if site == "NSCLC":
        assert mld_gy is not None and mhd_gy is not None
        feas_2a = (
            ntcp_map["normal_lungs"] <= 0.20
            and ntcp_map["esophagus_acute_rt_alone_belderbos2005"] <= 0.30
            and ntcp_map["spinal_cord"] <= 0.01
            and ntcp_map["pericardium"] <= 0.05
        )
        feas_2b = (
            ntcp_map["normal_lungs"] <= 0.20
            and ntcp_map["esophagus_acute_crt_huang2012"] <= 0.55
            and ntcp_map["spinal_cord"] <= 0.01
            and ntcp_map["pericardium"] <= 0.05
        )
        sum_row: dict[str, Any] = {
            "patient_id": pat, "ptv_median_gy": d_ptv_med, "ptv_d95_gy": ptv_d95_gy,
            "out_of_grid_voxel_frac": out_of_grid_voxel_frac,
            "mbd_ratio": mbd_gy / d_ptv_med,
            "mld_ratio": mld_gy / d_ptv_med, "mhd_ratio": mhd_gy / d_ptv_med,
            "feas_s_std_2a": feas_2a, "feas_s_std_2b": feas_2b, "ntcp": ntcp_map,
        }
    else:
        feas_3 = (
            ntcp_map["rectum"] <= 0.15
            and ntcp_map["urinary_bladder"] <= 0.15
            and ntcp_map["femoral_head_worst"] <= 0.05
        )
        sum_row = {
            "patient_id": pat, "ptv_median_gy": d_ptv_med, "ptv_d95_gy": ptv_d95_gy,
            "out_of_grid_voxel_frac": out_of_grid_voxel_frac,
            "mbd_ratio": mbd_gy / d_ptv_med,
            "mld_ratio": None, "mhd_ratio": None, "feas_s_std_3": feas_3, "ntcp": ntcp_map,
        }
    return dvh_rows, sum_row
