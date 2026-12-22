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
    assert load_validated_rtdose(ds_no_iop)[1] == "missing_iop"

    ds_nan_ps = _base_rtdose()
    ds_nan_ps.PixelSpacing = [float("nan"), 3.0]
    assert load_validated_rtdose(ds_nan_ps)[1] == "invalid_ipp_or_pixel_spacing"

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
