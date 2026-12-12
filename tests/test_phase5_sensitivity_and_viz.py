"""Deterministic unit and smoke tests for Phase 5 sensitivity audits & figures."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy.stats import qmc

from rfie.config import REPO_ROOT
from rfie.physics.windows_cuda import solve_w95_5_window_cuda
from rfie.search.tier2_init import standard_clinical_genome
from rfie.stats.geometry_sensitivity import (
    run_independent_tier_b_geometry_sensitivity,
    run_openkbp_n167_3oar_sensitivity,
)
from rfie.stats.global_sensitivity import compute_sobol_jansen
from rfie.stats.ntcp_and_lql_audits import _eval_lql_vs_lq_oar


def test_sobol_jansen_analytic_linear_invariants() -> None:
    """Verify Sobol S_i and S_Ti sum/ordering on analytic y = 3*x0 + 1*x1 + 0*x2."""
    d = 3
    n = 1024
    eng = qmc.Sobol(d=2 * d, scramble=True, seed=42)
    u = eng.random(n)
    a, b = u[:, :d], u[:, d:]

    def _fn(x: np.ndarray) -> np.ndarray:
        return 3.0 * x[:, 0] + 1.0 * x[:, 1]

    ya, yb = _fn(a), _fn(b)
    yab = np.column_stack([_fn(np.column_stack([a[:, :j], b[:, j], a[:, j + 1 :]])) for j in range(d)])  # noqa: E501
    res = compute_sobol_jansen(ya, yb, yab, n_boot=50)
    si, sti = res["S_i"], res["S_Ti"]
    # Exact analytical S_i = [0.9, 0.1, 0.0]
    assert abs(si[0] - 0.9) < 0.05
    assert abs(si[1] - 0.1) < 0.05
    assert abs(si[2]) < 0.02
    assert all(sti[j] >= si[j] - 0.05 for j in range(d))


def test_w95_5_huang_2b_unattainable_and_lql_geff_flag() -> None:
    """2B_NSCLC_Huang_CRT emits UNATTAINABLE_BASELINE_GT_5PCT; LQL flags uses_geff_approximation."""
    g_2b = standard_clinical_genome("2B_NSCLC_Huang_CRT")
    gaps = np.diff(g_2b.to_start_times()) - (g_2b.doses[:-1] / g_2b.dose_rates[:-1])
    res_w = solve_w95_5_window_cuda(
        "2B_NSCLC_Huang_CRT",
        torch.tensor(g_2b.doses, dtype=torch.float64),
        torch.tensor(np.maximum(gaps, 0.0), dtype=torch.float64),
        torch.tensor(g_2b.dose_rates, dtype=torch.float64),
    )
    assert res_w.attainable is False
    assert "UNATTAINABLE_BASELINE_GT_5PCT" in res_w.status

    lql = _eval_lql_vs_lq_oar("2B_NSCLC_Huang_CRT", g_2b, dev=torch.device("cpu"))
    assert lql["uses_geff_approximation"] is True


def test_independent_tier_b_zero_corr_and_n167_3oar_isolated() -> None:
    """Independent Tier B has |r|<0.15 across OARs; N=167 3-OAR sensitivity is strictly tagged."""
    stds = {c: standard_clinical_genome(c) for c in (
        "1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"
    )}
    geom = run_independent_tier_b_geometry_sensitivity(
        stds, stds, v_geom=300, seed=701, device=torch.device("cpu")
    )
    for cid, row in geom.items():
        assert row["max_abs_inter_oar_stratum_corr"] < 0.15, f"{cid} corr too high"

    pq_167 = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet"  # noqa: E501
    if not pq_167.is_file():
        pytest.skip("Requires gitignored N=167 3-OAR OpenKBP parquet")
    res_167 = run_openkbp_n167_3oar_sensitivity(
        stds["1A_HNSCC_Pure"], stds["1A_HNSCC_Pure"],
        parquet_path=pq_167, device=torch.device("cpu"),
    )
    assert res_167["n_cases"] == 167
    assert res_167["classification"] == "EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY"  # noqa: E501


def test_phase5_smoke_cli() -> None:
    """Run scripts/run_phase5_sensitivity_and_viz.py --smoke cleanly on CUDA/CPU."""
    need = (
        REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json",
        REPO_ROOT / "data" / "processed" / "openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet",  # noqa: E501
    )
    if not all(p.is_file() for p in need):
        pytest.skip("Requires gitignored OpenKBP / Phase 4B local artifacts")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase5_sensitivity_and_viz.py"), "--smoke"],  # noqa: E501
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Phase 5 smoke failed:\n{proc.stdout}\n{proc.stderr}"
