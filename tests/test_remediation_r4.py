"""Unit tests for Scientific Remediation Sprint R4 (SCI-18, 19, 20 & lock refresh)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from rfie.search.arm0_and_lens2 import OPENKBP_PRIMARY_PARQUET, load_openkbp_hnscc_cohort
from rfie.search.tier2_init import genome_from_lists, standard_clinical_genome
from rfie.stats.global_sensitivity import (
    JOINT_PARAM_NAMES,
    PARAM_NAMES,
    compute_morris_ee,
    run_4site_global_sensitivity,
)
from rfie.stats.ntcp_and_lql_audits import _eval_lql_vs_lq_oar


def _load_refresh_mod() -> Any:
    p = Path(__file__).resolve().parents[1] / "scripts" / "refresh_stage_input_lock.py"
    spec = importlib.util.spec_from_file_location("refresh_stage_input_lock", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not OPENKBP_PRIMARY_PARQUET.is_file(), reason="Requires OpenKBP parquet")
def test_sci18_joint_tumour_plus_oar_sobol_decomposition() -> None:
    """SCI-18: joint Sobol has 10 params (8 tumour + 2 OAR) with non-zero OAR S_Ti."""
    cohort = load_openkbp_hnscc_cohort(OPENKBP_PRIMARY_PARQUET, device=torch.device("cpu"))
    ol = {
        c: standard_clinical_genome(c)
        for c in ("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "4_GBM")
    }
    ol["3_PROSTATE"] = genome_from_lists(
        [3.2] * 20, [24.0 * i for i in range(20)], [360.0] * 20
    )
    gs = run_4site_global_sensitivity(
        ol, cohort=cohort, n_sobol=16, r_morris=4, device=torch.device("cpu")
    )
    assert len(gs["parameters"]) == 8 and tuple(gs["parameters"]) == PARAM_NAMES
    assert len(gs["joint_parameters"]) == 10 and tuple(gs["joint_parameters"]) == JOINT_PARAM_NAMES
    # Check 3_PROSTATE (Tier B OARs active without OpenKBP)
    p3 = gs["sites"]["3_PROSTATE"]
    fixed = p3["sobol_tumour_conditional_fixed_oar"]
    joint = p3["sobol_joint_tumour_plus_oar"]
    assert fixed["estimand"] == "TUMOUR_KINETIC_CONTRIBUTION_AT_FIXED_NOMINAL_OAR_SURVIVAL"
    assert joint["estimand"] == "JOINT_TUMOUR_AND_OAR_DELTA_P_PLUS_INDEP"
    assert len(joint["S_Ti"]) == 10
    assert max(joint["S_Ti"][8], joint["S_Ti"][9]) > 0.0


def test_sci19_randomized_direction_morris_linear_exactness() -> None:
    """SCI-19: Morris visits +/- steps across [0,1] grid & recovers exact |c_k|."""
    coeffs = np.array([2.5, -1.2, 0.75, -3.0, 0.4, 1.8], dtype=np.float64)
    bounds = np.tile([0.0, 1.0], (len(coeffs), 1))
    seen_vals: list[np.ndarray] = []

    def _linear(x: np.ndarray) -> np.ndarray:
        seen_vals.append(x.copy())
        return x @ coeffs

    res = compute_morris_ee(_linear, bounds, r_traj=40, n_levels=6, seed=202699)
    assert res["design"] == "RANDOMIZED_DIRECTION_MORRIS_P6_DELTA06"
    assert 0.30 <= res["pos_step_frac"] <= 0.70
    x_all = np.vstack(seen_vals)
    assert float(np.min(x_all)) == pytest.approx(0.0, abs=1e-12)
    assert float(np.max(x_all)) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(res["mu"], coeffs, atol=1e-10)
    assert np.allclose(res["mu_star"], np.abs(coeffs), atol=1e-10)
    assert all(s < 1e-10 for s in res["sigma"])


def test_sci20_lql_audit_lkb_scoped_and_logistic_null() -> None:
    """SCI-20: LKB OARs get delta_lql_minus_lq; logistic OARs get null & NA tag."""
    g_2b = standard_clinical_genome("2B_NSCLC_Huang_CRT")
    res_2b = _eval_lql_vs_lq_oar("2B_NSCLC_Huang_CRT", g_2b, dev=torch.device("cpu"))
    assert res_2b["scope_qualification"] == "LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL"  # noqa: E501
    esoph = res_2b["by_oar"]["esophagus_acute_crt_huang2012"]
    assert esoph["lql_applicability"] == "NOT_APPLICABLE_PHYSICAL_MEAN_DOSE_LOGISTIC"
    assert esoph["ntcp_lql"] is None and esoph["delta_lql_minus_lq"] is None

    lung = res_2b["by_oar"]["normal_lungs"]
    assert lung["lql_applicability"] == "APPLICABLE_LKB_EQD2"
    assert lung["delta_lql_minus_lq"] is not None

    g_3 = standard_clinical_genome("3_PROSTATE")
    res_3 = _eval_lql_vs_lq_oar("3_PROSTATE", g_3, dev=torch.device("cpu"))
    assert all(v["lql_applicability"] == "APPLICABLE_LKB_EQD2" for v in res_3["by_oar"].values())


def test_refresh_stage_input_lock_tmp_path(tmp_path: Path) -> None:
    """Stage lock refresh updates canonical LF SHA-256 and fails if artifact is missing."""
    mod = _load_refresh_mod()
    p_art = tmp_path / "results" / "phase3" / "tier1_pareto_seeds.parquet"
    p_art.parent.mkdir(parents=True, exist_ok=True)
    p_art.write_bytes(b"dummy-parquet-bytes")

    p_txt = tmp_path / "data" / "processed" / "dummy.json"
    p_txt.parent.mkdir(parents=True, exist_ok=True)
    p_txt.write_bytes(b'{"a": 1}\r\n')

    lock_p = tmp_path / "results" / "phase4" / "phase4a_input_lock.json"
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    lock_p.write_text(
        json.dumps({
            "phase1_inputs": {
                "dummy": {"relpath": "data/processed/dummy.json", "sha256": "0" * 64}
            },
            "phase3_inputs": {
                "t1": {"relpath": "results/phase3/tier1_pareto_seeds.parquet", "sha256": "1" * 64}
            },
        }),
        encoding="utf-8",
    )

    changes = mod.refresh_stage_lock("4a", root=tmp_path)
    assert len(changes) == 2
    updated = json.loads(lock_p.read_text(encoding="utf-8"))
    assert updated["phase1_inputs"]["dummy"]["sha256"] == mod.canonical_lf_sha256(p_txt)
    assert updated["phase3_inputs"]["t1"]["sha256"] == mod.canonical_lf_sha256(p_art)

    p_art.unlink()
    with pytest.raises(FileNotFoundError):
        mod.refresh_stage_lock("4a", root=tmp_path)


def test_p5_fig3_elpd_cluster_and_ledger_r2_schema(tmp_path: Path) -> None:
    """Regression: _fig3_phase4a handles elpd_proto_c_cluster & n_calibration_points_direct_sf."""
    import csv

    from rfie.config import REPO_ROOT
    from rfie.viz.publication_figures import _fig3_phase4a

    op_p = REPO_ROOT / "results" / "phase4" / "phase4a_operating_point_sensitivity.csv"
    if not op_p.is_file():
        pytest.skip("Requires phase4a_operating_point_sensitivity.csv")
    stack_s = {
        "bayesian_models": {
            "n_calibration_points_direct_sf": 2853,
            "models": {
                m: {"elpd_proto_c_cluster": -2.2 + 0.01 * i, "stacking_weight": 0.25}
                for i, m in enumerate(("LQ", "LQL", "USC", "IndRep"))
            },
        }
    }
    setb = {
        "1A_HNSCC_Pure": {"p_setB_h1a_union": 0.99, "secondary_p_h1b_tau_only": 0.10}
    }
    with op_p.open(encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) > 0
    files = _fig3_phase4a(tmp_path, stack_s, setb)
    assert len(files) == 2 and all((tmp_path / f).is_file() for f in files)
