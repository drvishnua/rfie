"""Unit tests for Phase 1A OpenKBP Tier A1 ingestion and contour audit."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy import stats

from rfie.config import REPO_ROOT
from rfie.data.openkbp_ingest import (
    audit_openkbp_cohort,
    build_phase5_3oar_sensitivity_cohort,
    compute_d003cc_gy,
    compute_equal_volume_dvh,
    eval_s_std_lkb_ntcp,
    ingest_openkbp_cohort,
    load_hnscc_pure_oar_specs,
)


def _write_sparse_mask(path: Path, indices: list[int]) -> None:
    lines = [",data"] + [f"{idx}," for idx in indices]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_case(
    case_dir: Path,
    *,
    voxel_dims_mm: tuple[float, float, float] = (2.0, 2.0, 2.5),
    ptv_dose: float = 70.0,
    rp_doses: list[float] | None = None,
    lp_doses: list[float] | None = None,
    cord_doses: list[float] | None = None,
    bs_doses: list[float] | None = None,
    larynx_doses: list[float] | None = None,
    omit_file: str | None = None,
    empty_file: str | None = None,
    bad_dose_token: str | None = None,
    omit_dose_first_k: tuple[str, int] | None = None,
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    if omit_file != "voxel_dimensions.csv":
        if empty_file == "voxel_dimensions.csv":
            (case_dir / "voxel_dimensions.csv").write_text("", encoding="utf-8")
        else:
            (case_dir / "voxel_dimensions.csv").write_text(
                "\n".join(f"{v:.6f}" for v in voxel_dims_mm) + "\n", encoding="utf-8"
            )

    rp = rp_doses if rp_doses is not None else [42.0] * 40
    lp = lp_doses if lp_doses is not None else [21.0] * 40
    cord = cord_doses if cord_doses is not None else [30.0] * 40
    bs = bs_doses if bs_doses is not None else [28.0] * 40
    lar = larynx_doses if larynx_doses is not None else [35.0] * 40

    structures = {
        "PTV70.csv": [ptv_dose] * 40,
        "RightParotid.csv": rp,
        "LeftParotid.csv": lp,
        "SpinalCord.csv": cord,
        "Brainstem.csv": bs,
        "Larynx.csv": lar,
    }

    dose_lines = [",data"]
    next_idx = 0
    for fname, vals in structures.items():
        idxs = list(range(next_idx, next_idx + len(vals)))
        next_idx += len(vals)
        for pos, (idx, dval) in enumerate(zip(idxs, vals, strict=True)):
            if omit_dose_first_k and omit_dose_first_k[0] == fname and pos < omit_dose_first_k[1]:
                continue
            dose_lines.append(f"{idx},{dval}")
        if omit_file == fname:
            continue
        if empty_file == fname:
            _write_sparse_mask(case_dir / fname, [])
        else:
            _write_sparse_mask(case_dir / fname, idxs)

    if bad_dose_token is not None:
        dose_lines.append(f"{next_idx},{bad_dose_token}")
    if omit_file != "dose.csv":
        content = "" if empty_file == "dose.csv" else "\n".join(dose_lines) + "\n"
        (case_dir / "dose.csv").write_text(content, encoding="utf-8")


def test_complete_case_and_contralateral_parotid(tmp_path: Path) -> None:
    """Complete case is included and strictly picks lower-mean-dose parotid."""
    tp = tmp_path / "train-pats"
    _write_case(tp / "pt_1", rp_doses=[45.0] * 40, lp_doses=[18.0] * 40)
    out_pq = tmp_path / "out.parquet"
    audit = audit_openkbp_cohort(tp, out_pq, min_eligible=1)
    assert audit["n_eligible"] == 1
    assert audit["eligible_case_ids"] == ["pt_1"]
    assert audit["gate10_pass"] is True
    assert out_pq.exists()
    # In pt_1 LeftParotid has mean 18 Gy < RightParotid 45 Gy -> s=18/70 -> EQD2 < TD50=39.9
    assert audit["baseline_S_std_summary"]["oars"]["parotid_contralateral"]["feasible_pct"] == 100.0


def test_missing_or_empty_contour_deterministic_exclusion(tmp_path: Path) -> None:
    """Missing or empty Larynx.csv triggers deterministic exclusion without imputation."""
    tp = tmp_path / "train-pats"
    _write_case(tp / "pt_1", omit_file="Larynx.csv")
    _write_case(tp / "pt_2", empty_file="Larynx.csv")
    audit = audit_openkbp_cohort(tp, tmp_path / "out.parquet", min_eligible=0)
    assert audit["n_eligible"] == 0
    assert audit["excluded_cases"]["pt_1"] == ["missing_file:Larynx.csv"]
    assert audit["excluded_cases"]["pt_2"] == ["empty_mask:Larynx.csv"]


def test_d003cc_from_voxel_dimensions() -> None:
    """Verify exact D0.03cc calculation from voxel_dimensions.csv volume."""
    # 2 x 2 x 2.5 mm = 10 mm^3 = 0.01 cc/voxel -> 0.03 cc = 3rd hottest voxel!
    voxel_vol_cc = (2.0 * 2.0 * 2.5) / 1000.0
    doses = np.array([10.0, 20.0, 48.0, 50.0, 55.0], dtype=np.float64)
    assert math.isclose(compute_d003cc_gy(doses, voxel_vol_cc), 48.0, rel_tol=1e-12)


def test_per_bin_bed_eqd2_geud_lkb_order() -> None:
    """Verify exact nonlinear per-bin BED -> EQD2 -> gEUD -> LKB ordering."""
    specs = load_hnscc_pure_oar_specs()
    cord = specs["spinal_cord"]
    s_vox = np.array([0.0] * 10 + [0.8] * 10, dtype=np.float64)
    s_bins, v_bins = compute_equal_volume_dvh(s_vox, n_bins=20)
    ntcp, geud = eval_s_std_lkb_ntcp(s_bins, v_bins, cord)

    # Analytical calculation for s=0.8 over half the volume (n=0.05 -> a=20, rho_O=2.0)
    bed_hi = 0.8 * 70.0 + (0.8**2) * (35.0 * 4.0) / 2.0
    eqd2_hi = bed_hi / (1.0 + 2.0 / 2.0)
    expected_geud = (0.5 * (eqd2_hi ** (1.0 / cord.n_val))) ** cord.n_val
    expected_ntcp = float(
        stats.norm.cdf((expected_geud - cord.td50_gy) / (cord.m_val * cord.td50_gy))
    )
    assert math.isclose(geud, expected_geud, rel_tol=1e-12)
    assert math.isclose(ntcp, expected_ntcp, rel_tol=1e-12)


def test_nan_and_negative_dose_rejection_and_min_eligible_error(tmp_path: Path) -> None:
    """NaN/negative doses trigger deterministic rejection and N_eligible < N_min raises."""
    tp = tmp_path / "train-pats"
    _write_case(tp / "pt_1", bad_dose_token="nan")
    _write_case(tp / "pt_2", bad_dose_token="-1.5")
    audit = audit_openkbp_cohort(tp, tmp_path / "out.parquet", min_eligible=0)
    assert audit["excluded_cases"]["pt_1"] == ["non_finite_dose:dose.csv"]
    assert audit["excluded_cases"]["pt_2"] == ["non_finite_dose:dose.csv"]

    with pytest.raises(ValueError, match="Gate 10 hard failure"):
        ingest_openkbp_cohort(tp, tmp_path / "out2.parquet", min_eligible=78)
    fail_audit = audit_openkbp_cohort(tp, tmp_path / "out3.parquet", min_eligible=78)
    assert fail_audit["gate10_pass"] is False


def test_sparse_dose_zerofill_and_noncubic_voxel_d003cc(tmp_path: Path) -> None:
    """Sparse omitted voxels zero-fill to 0.0 Gy and non-cubic voxel dims scale D0.03cc."""
    tp = tmp_path / "train-pats"
    _write_case(
        tp / "pt_1", voxel_dims_mm=(1.0, 2.0, 5.0),
        bs_doses=[60.0, 55.0, 50.0, 40.0, 30.0] + [10.0] * 35,
        omit_dose_first_k=("Brainstem.csv", 2),
    )
    _write_case(
        tp / "pt_2", voxel_dims_mm=(2.0, 2.5, 4.0),
        bs_doses=[60.0, 50.0, 40.0] + [10.0] * 37,
    )
    pq_path = tmp_path / "primary.parquet"
    audit_openkbp_cohort(tp, pq_path, min_eligible=2)
    rows = {r["case_id"]: json.loads(r["oars_json"]) for r in pq.read_table(pq_path).to_pylist()}
    bs1 = rows["pt_1"]["brainstem"]
    assert math.isclose(bs1["mean_dose_raw_gy"], 11.75, rel_tol=1e-12)
    assert math.isclose(bs1["d003cc_raw_gy"], 30.0, rel_tol=1e-12)
    assert math.isclose(sum(bs1["s_Ok"]) / 20.0, 11.75 / 70.0, rel_tol=1e-12)
    assert math.isclose(rows["pt_2"]["brainstem"]["d003cc_raw_gy"], 55.0, rel_tol=1e-12)


def test_phase5_3oar_non_pooling_isolation(tmp_path: Path) -> None:
    """Primary 4-OAR and Phase 5 3-OAR cohorts remain isolated, with primary strictly subset."""
    tp = tmp_path / "train-pats"
    _write_case(tp / "pt_1")
    _write_case(tp / "pt_2", omit_file="Larynx.csv")
    _write_case(tp / "pt_3", omit_file="Brainstem.csv")

    p4 = audit_openkbp_cohort(tp, tmp_path / "primary_4oar.parquet", min_eligible=1)
    p3 = build_phase5_3oar_sensitivity_cohort(
        tp, tmp_path / "phase5_3oar.parquet",
        primary_eligible_case_ids=p4["eligible_case_ids"], min_eligible=2,
    )
    assert p4["eligible_case_ids"] == ["pt_1"]
    assert p3["eligible_case_ids"] == ["pt_1", "pt_2"]
    assert p3["primary_is_strict_subset"] is True
    assert set(p4["eligible_case_ids"]).issubset(set(p3["eligible_case_ids"]))
    for row in pq.read_table(tmp_path / "phase5_3oar.parquet").to_pylist():
        oars = json.loads(row["oars_json"])
        assert set(oars.keys()) == {"spinal_cord", "brainstem", "parotid_contralateral"}


def test_sha256_continuity_mismatch_detection(tmp_path: Path) -> None:
    """Verify SHA-256 continuity check detects Parquet hash mismatch deterministically."""
    spec = importlib.util.spec_from_file_location(
        "run_phase1_openkbp_gate10", REPO_ROOT / "scripts" / "run_phase1_openkbp_gate10.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tp = tmp_path / "train-pats"
    _write_case(tp / "pt_1")
    audit = audit_openkbp_cohort(tp, tmp_path / "check.parquet", min_eligible=1)
    actual_sha = str(audit["processed_artifact_sha256"])
    assert mod.verify_sha256_continuity(actual_sha, actual_sha) is True
    assert mod.verify_sha256_continuity(actual_sha, "0" * 64) is False
