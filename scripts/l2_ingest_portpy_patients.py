"""Level 2 Phase 1 Step 3: Selective real-patient PortPy.AI RTDOSE/DVH/EDIC ingestion.

Downloads ONLY CT_MetaData.json, StructureSet_MetaData.json, StructureSet_Data.h5, and
DicomFiles/rt_dose_echo_imrt.dcm (STRICTLY excluding Beams/ and raw CT slice DICOMs)
into git-ignored data/raw/portpy_selected/ (cc-by-nc-4.0, never redistributed).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from l2_portpy_dvh_utils import (
    build_dvh_and_audit_rows,
    extract_mask_doses,
    find_entry,
    sha256_file,
)
from l2_rtdose_geometry import load_validated_rtdose, verify_ct_h5_to_rtdose_bbox
from rfie.config import REPO_ROOT
from rfie.physics.ntcp_cuda import OarModelSpec, load_ntcp_registry_specs

_HF_REPO = "PortPy-Project/PortPy_Dataset"
_HF_REV = "336b356c4b3066ece5136ccd099c80f270b4f8c4"
_RAW_DIR = REPO_ROOT / "data" / "raw" / "portpy_selected"
_OUT_DIR = REPO_ROOT / "data" / "processed" / "level2"
_MAN_PATH = REPO_ROOT / "manifests" / "level2" / "l2_data_provenance_manifest.json"
_AUDIT_PATH = REPO_ROOT / "audits" / "level2" / "l2_phase1_ingestion_audit.json"


def _dl_retry(rel_path: str, retries: int = 5) -> Path:
    dest = _RAW_DIR / rel_path
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{_HF_REPO}/resolve/{_HF_REV}/{rel_path}"
    delay = 3.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "RFIE-Level2/2.0"})
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req, timeout=60.0) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(1 << 18):
                    fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1}/{retries} {rel_path}: {exc}", flush=True)
            time.sleep(delay)
            delay = min(delay * 2.0, 60.0)
    raise RuntimeError(f"Failed download: {rel_path}")


def _has_complete_metadata(row: dict[str, Any], site: str) -> tuple[bool, str | None]:
    p_sm = _dl_retry(str(row["structureset_metadata"]))
    names = {
        str(x["name"]).upper()
        for x in json.loads(p_sm.read_text(encoding="utf-8"))
        if "structure_mask_3d_File" in x
    }
    if not ({"PTV", "PTV_TOTAL", "PTV1"} & names and {"BODY", "PATIENT", "EXTERNAL"} & names):
        return False, "missing_ptv_or_body"
    if site == "NSCLC":
        ok_lng = bool({"LUNGS_NOT_GTV", "LUNG_TOT_GTV"} & names) or bool(
            {"LUNG_L", "LEFT_LUNG"} & names and {"LUNG_R", "RIGHT_LUNG"} & names
        )
        ok_all = (
            ok_lng and bool({"ESOPHAGUS", "ESOPH"} & names)
            and bool({"HEART", "PERICARDIUM"} & names)
            and bool({"CORD", "SPINALCORD", "SPINAL_CORD"} & names)
        )
        return (True, None) if ok_all else (False, "missing_required_nsclc_oar")
    ok_p = (
        "RECTUM" in names and bool({"BLADDER", "URINARY_BLADDER"} & names)
        and bool({"FEMUR_L", "FEMORAL_HEAD_L", "FEMUR_HEAD_L"} & names)
        and bool({"FEMUR_R", "FEMORAL_HEAD_R", "FEMUR_HEAD_R"} & names)
    )
    return (True, None) if ok_p else (False, "missing_required_prostate_oar")


def _prefetch_pair(row: dict[str, Any]) -> bool:
    dose_rel = row.get("rt_dose_echo_imrt") or row.get("rt_dose_echo_vmat")
    if not dose_rel:
        return False
    _dl_retry(str(row["ct_metadata"]))
    _dl_retry(str(row["structureset_data"]))
    _dl_retry(str(dose_rel))
    return True


def _process_patient(
    row: dict[str, Any],
    site: str,
    spec_lookup: dict[tuple[str, str], OarModelSpec],
    *,
    drop_raw_after: bool,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None, str | None]:
    pat = str(row["patient_id"])
    dose_rel = row.get("rt_dose_echo_imrt") or row.get("rt_dose_echo_vmat")
    if not dose_rel:
        return None, None, "missing_rtdose"
    p_ct = _dl_retry(str(row["ct_metadata"]))
    p_sm = _dl_retry(str(row["structureset_metadata"]))
    p_h5 = _dl_retry(str(row["structureset_data"]))
    p_dc = _dl_retry(str(dose_rel))

    try:
        ct_m = json.loads(p_ct.read_text(encoding="utf-8"))
        dir_raw = ct_m.get("direction")
        if dir_raw is None:
            return None, None, "missing_ct_direction"
        dir_arr = np.asarray([float(v) for v in dir_raw], dtype=np.float64)
        if dir_arr.shape != (9,) or not np.all(np.isfinite(dir_arr)):
            return None, None, "invalid_ct_direction"
        if not np.allclose(dir_arr, [1, 0, 0, 0, 1, 0, 0, 0, 1], atol=1e-3):
            return None, None, "non_axial_direction"
        ox, oy, oz = (float(v) for v in ct_m["origin_xyz_mm"])
        rx, ry, rz = (float(v) for v in ct_m["resolution_xyz_mm"])
        vox_cc = (rx * ry * rz) / 1000.0
        entries = {
            str(x["name"]).upper(): x
            for x in json.loads(p_sm.read_text(encoding="utf-8"))
            if "structure_mask_3d_File" in x
        }
        expected_for = str(ct_m.get("frame_of_reference_uid") or "") or None
        vd, gd_err = load_validated_rtdose(
            p_dc,
            expected_frame_of_ref_uid=expected_for,
            allow_external_h5_ct_without_for_uid=(expected_for is None),
        )
        if gd_err is not None or vd is None:
            return None, None, str(gd_err or "invalid_rtdose")
        if expected_for is None and not verify_ct_h5_to_rtdose_bbox(vd, ct_m)["bbox_overlap_ok"]:
            return None, None, "ct_rtdose_bbox_disjoint"

        max_oog = 0.0
        with h5py.File(p_h5, "r") as hf:
            def _load(ent: dict[str, Any] | None) -> np.ndarray | None:
                nonlocal max_oog
                if ent is None:
                    return None
                k = str(ent["structure_mask_3d_File"]).split("/", 1)[-1]
                if k not in hf:
                    return None
                vals, oog_f = extract_mask_doses(hf[k], vd, ox, oy, oz, rx, ry, rz)
                max_oog = max(max_oog, oog_f)
                return vals

            e_ptv = find_entry(entries, ("PTV", "PTV_TOTAL", "PTV1"))
            e_body = find_entry(entries, ("BODY", "PATIENT", "EXTERNAL"))
            if e_ptv is None or e_body is None:
                return None, None, "missing_ptv_or_body"
            d_ptv, d_body = _load(e_ptv), _load(e_body)
            if d_ptv is None or d_ptv.size == 0 or d_body is None or d_body.size == 0:
                return None, None, "empty_ptv_or_body"
            d_ptv_med = float(np.median(d_ptv))
            ptv_d95 = float(np.percentile(d_ptv, 5.0))
            lo, hi = (50.0, 75.0) if site == "NSCLC" else (25.0, 85.0)
            if not (lo <= d_ptv_med <= hi):
                return None, None, f"rx_out_of_range_{d_ptv_med:.1f}Gy"
            body_vol_cc, mbd_gy = float(d_body.size * vox_cc), float(np.mean(d_body))

            mld_opt: float | None = None
            mhd_opt: float | None = None
            if site == "NSCLC":
                e_esoph = find_entry(entries, ("ESOPHAGUS", "ESOPH"))
                e_heart = find_entry(entries, ("HEART", "PERICARDIUM"))
                e_cord = find_entry(entries, ("CORD", "SPINALCORD", "SPINAL_CORD"))
                e_ll = find_entry(entries, ("LUNG_L", "LEFT_LUNG"))
                e_lr = find_entry(entries, ("LUNG_R", "RIGHT_LUNG"))
                e_lng_ng = find_entry(entries, ("LUNGS_NOT_GTV", "LUNG_TOT_GTV"))
                if not all((e_esoph, e_heart, e_cord)) or (
                    e_lng_ng is None and not (e_ll and e_lr)
                ):
                    return None, None, "missing_required_nsclc_oar"
                d_lung = _load(e_lng_ng) if e_lng_ng is not None else None
                if d_lung is None:
                    dl1, dl2 = _load(e_ll), _load(e_lr)
                    if dl1 is None or dl2 is None:
                        return None, None, "empty_lung_mask"
                    d_lung = np.concatenate([dl1, dl2])
                d_esoph, d_heart, d_cord = _load(e_esoph), _load(e_heart), _load(e_cord)
                if any(x is None or x.size == 0 for x in (d_lung, d_esoph, d_heart, d_cord)):
                    return None, None, "empty_nsclc_oar"
                assert d_esoph is not None and d_heart is not None and d_cord is not None
                mld_opt, mhd_opt = float(np.mean(d_lung)), float(np.mean(d_heart))
                if not (mld_opt < d_ptv_med and mbd_gy < mld_opt):
                    return None, None, "alignment_sanity_failed_lung"
                oars = {
                    "normal_lungs": d_lung,
                    "esophagus_acute_rt_alone_belderbos2005": d_esoph,
                    "esophagus_acute_crt_huang2012": d_esoph,
                    "spinal_cord": d_cord, "pericardium": d_heart,
                }
            else:
                e_rec = find_entry(entries, ("RECTUM",))
                e_bld = find_entry(entries, ("BLADDER", "URINARY_BLADDER"))
                e_fl = find_entry(entries, ("FEMUR_L", "FEMORAL_HEAD_L", "FEMUR_HEAD_L"))
                e_fr = find_entry(entries, ("FEMUR_R", "FEMORAL_HEAD_R", "FEMUR_HEAD_R"))
                if not all((e_rec, e_bld, e_fl, e_fr)):
                    return None, None, "missing_required_prostate_oar"
                d_rec, d_bld, d_fl, d_fr = _load(e_rec), _load(e_bld), _load(e_fl), _load(e_fr)
                if any(x is None or x.size == 0 for x in (d_rec, d_bld, d_fl, d_fr)):
                    return None, None, "empty_prostate_oar"
                assert d_rec is not None and d_bld is not None and d_fl is not None and d_fr is not None  # noqa: E501
                if not (float(np.mean(d_rec)) < d_ptv_med and mbd_gy < float(np.mean(d_rec))):
                    return None, None, "alignment_sanity_failed_prostate"
                d_fw = d_fl if float(np.mean(d_fl)) >= float(np.mean(d_fr)) else d_fr
                oars = {"rectum": d_rec, "urinary_bladder": d_bld, "femoral_head_worst": d_fw}

        if max_oog > 0.01:
            return None, None, f"out_of_grid_exceeds_1pct_{max_oog:.4f}"

        dr, sr = build_dvh_and_audit_rows(
            pat, site, d_ptv_med, body_vol_cc, mbd_gy, mld_opt, mhd_opt,
            oars, str(dose_rel).split("/")[-1], spec_lookup,
            ptv_d95_gy=ptv_d95, out_of_grid_voxel_frac=max_oog,
        )
        return dr, sr, None
    finally:
        if drop_raw_after:
            for fp in (p_h5, p_dc):
                if fp.is_file():
                    fp.unlink()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-site", type=int, default=0, help="0=all eligible")
    ap.add_argument("--drop-raw-after", action="store_true")
    args = ap.parse_args()

    info_path = _RAW_DIR / "data_info.jsonl"
    if not info_path.is_file():
        _dl_retry("data_info.jsonl")
    all_rows = [json.loads(ln) for ln in info_path.read_text(encoding="utf-8").splitlines() if ln.strip()]  # noqa: E501

    specs_all = load_ntcp_registry_specs()
    spec_lookup = {
        (s.site_id, s.organ_id): s
        for s in specs_all if s.site_id in ("NSCLC", "PROSTATE")
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _MAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    _AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "hf_repo": _HF_REPO, "hf_revision": _HF_REV, "license": "cc-by-nc-4.0",
        "non_redistribution_notice": "Raw PortPy.AI CC-BY-NC-4.0 files stay strictly in git-ignored data/raw/portpy_selected/ and are never redistributed.",  # noqa: E501
        "sites": {},
    }
    for site, prefix in (("NSCLC", "Lung_"), ("PROSTATE", "Prostate_")):
        cands = sorted(
            (r for r in all_rows if str(r["patient_id"]).startswith(prefix) and "phantom" not in str(r["patient_id"]).lower()),  # noqa: E501
            key=lambda r: str(r["patient_id"]),
        )
        if args.max_per_site > 0:
            cands = cands[: args.max_per_site]
        dvh_all: list[dict[str, Any]] = []
        ok_summaries: list[dict[str, Any]] = []
        excl: dict[str, int] = {}
        elig_rows: list[dict[str, Any]] = []
        for r in cands:
            ok_m, m_rsn = _has_complete_metadata(r, site)
            if ok_m:
                elig_rows.append(r)
            else:
                assert m_rsn is not None
                excl[m_rsn] = excl.get(m_rsn, 0) + 1
        print(f"[{site}] prefilter: {len(elig_rows)}/{len(cands)} complete contours", flush=True)

        def _safe_prefetch(rr: dict[str, Any]) -> tuple[dict[str, Any], bool]:
            try:
                return rr, _prefetch_pair(rr)
            except Exception as exc:
                print(f"  WARN prefetch {rr.get('patient_id')}: {exc}", flush=True)
                return rr, False

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            fetched = list(ex.map(_safe_prefetch, elig_rows))

        for idx, (r, ok_dl) in enumerate(fetched, start=1):
            if not ok_dl:
                excl["download_or_parse_error"] = excl.get("download_or_parse_error", 0) + 1
                continue
            try:
                dr, sr, reason = _process_patient(r, site, spec_lookup, drop_raw_after=args.drop_raw_after)  # noqa: E501
            except Exception as exc:
                print(f"  WARN {r.get('patient_id')}: {exc}", flush=True)
                dr, sr, reason = None, None, "download_or_parse_error"
            if reason is not None:
                excl[reason] = excl.get(reason, 0) + 1
            else:
                assert dr is not None and sr is not None
                dvh_all.extend(dr)
                ok_summaries.append(sr)
            if idx % 15 == 0 or idx == len(fetched):
                print(f"[{site}] {idx}/{len(fetched)} ok={len(ok_summaries)} excl={sum(excl.values())}", flush=True)  # noqa: E501

        out_pq = _OUT_DIR / f"portpy_{site.lower()}_20bin_dvhs.parquet"
        pd.DataFrame(dvh_all).to_parquet(out_pq, index=False)
        mbds = [float(x["mbd_ratio"]) for x in ok_summaries]
        s_info: dict[str, Any] = {
            "inspected_count": len(cands), "ingested_count": len(ok_summaries),
            "excluded_reasons": excl,
            "output_parquet": str(out_pq.relative_to(REPO_ROOT)),
            "output_parquet_sha256": sha256_file(out_pq),
            "mbd_ratio_summary": {
                "min": round(min(mbds), 5) if mbds else None,
                "median": round(float(np.median(mbds)), 5) if mbds else None,
                "mean": round(float(np.mean(mbds)), 5) if mbds else None,
                "max": round(max(mbds), 5) if mbds else None,
            },
        }
        if site == "NSCLC":
            mlds = [float(x["mld_ratio"]) for x in ok_summaries]
            mhds = [float(x["mhd_ratio"]) for x in ok_summaries]
            s_info["mld_ratio_median"] = round(float(np.median(mlds)), 5) if mlds else None
            s_info["mhd_ratio_median"] = round(float(np.median(mhds)), 5) if mhds else None
            s_info["s_std_2a_feasible_count"] = sum(1 for x in ok_summaries if x["feas_s_std_2a"])
            s_info["s_std_2b_feasible_count"] = sum(1 for x in ok_summaries if x["feas_s_std_2b"])
        else:
            s_info["s_std_3_feasible_count"] = sum(1 for x in ok_summaries if x["feas_s_std_3"])
        summary["sites"][site] = s_info

    _MAN_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _AUDIT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
