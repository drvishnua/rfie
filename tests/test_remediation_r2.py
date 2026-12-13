"""Sprint R2 remediation tests (SCI-02,07,08,09,12,13,14,15,16,17,23,26)."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import multivariate_normal

from rfie.calibration.bayesian_models import (
    _run_cluster_hmc,
    cluster_gaussian_loglik,
)
from rfie.calibration.calibration_data import (
    CalibrationRecord,
    _extract_year,
    protocol_a_chronological_splits,
    protocol_c_cellline_holdout,
    protocol_c_grouped_folds,
    split_direct_vs_derived_records,
)
from rfie.calibration.hmc_diagnostics import (
    compute_chain_binary_mcse,
    compute_vehtari_split_rhat_ess,
)
from rfie.calibration.hmc_sampler import run_adaptive_hmc


def _make_rec(
    idx: int,
    *,
    exp: str,
    doi: str,
    cell: str,
    dose: float | None,
    sf: float | None,
    alpha: float | None = None,
    beta: float | None = None,
    year: int | None = None,
) -> CalibrationRecord:
    return CalibrationRecord(
        record_content_hash=f"h{idx}",
        experiment_identity_key=exp,
        evidence_domain="in_vitro",
        source_registry="storedb_hrs_irr",
        source_doi_or_id=doi,
        cell_line_or_cohort=cell,
        endpoint_type="clonogenic",
        dose_gy=dose,
        alpha_gy_inv=alpha,
        beta_gy_inv2=beta,
        surviving_fraction=sf,
        pub_year=year,
        strict_photon_confirmed=True,
        observation_type="direct_sf" if (dose is not None and sf is not None) else "derived_ab",
    )


def test_balanced_4_chain_extraction_and_diagnostics() -> None:
    """Requesting n_draws=1000 from 4 chains returns 250 draws per chain & exact diagnostics."""
    d_np = np.tile(np.array([1.0, 2.0, 4.0, 6.0]), 15)
    y_np = 0.30 * d_np + 0.035 * (d_np ** 2)

    def _lp(m: str, th: torch.Tensor, d: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = torch.exp(th[0]) * d + torch.exp(th[1]) * (d ** 2)
        sig = torch.exp(th[2])
        return -0.5 * torch.sum(((y - pred) / sig) ** 2 + 2.0 * th[2]) - 0.5 * torch.sum(th[:3] ** 2)  # noqa: E501

    flat, diag = run_adaptive_hmc(
        _lp, "LQ", d_np, y_np, seed=42, n_draws=1000, n_chains=4, warmup=80,
        x0=np.array([math.log(0.30), math.log(0.035), math.log(0.1)]),
        bounds=[(-5.0, 1.0), (-7.0, 0.0), (-5.0, 2.0)],
        active_dims=(0, 1, 2),
    )
    assert flat.shape == (1000, 3)
    counts = np.bincount(diag["chain_ids"], minlength=4)
    assert counts.tolist() == [250, 250, 250, 250]
    c3d = diag["chains_3d"]
    r_chk = max(compute_vehtari_split_rhat_ess(c3d[:, :, j])[0] for j in range(3))
    assert abs(round(r_chk, 4) - diag["split_rhat_max"]) < 1e-6


def test_sbc_hierarchical_cluster_parameter_recovery() -> None:
    """SBC on 40 synthetic experiments recovers true (alpha, beta, sigma_obs, tau_exp)."""
    rng = np.random.default_rng(42)
    a_true, b_true, sig_true, tau_true = 0.32, 0.038, 0.08, 0.12
    doses_grid = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    d_list, y_list, c_list = [], [], []
    for e in range(80):
        u_e = float(rng.normal(0.0, tau_true))
        for dv in doses_grid:
            eps = float(rng.normal(0.0, sig_true))
            d_list.append(dv)
            y_list.append(a_true * dv + b_true * (dv ** 2) + u_e + eps)
            c_list.append(e)
    draws, diag = _run_cluster_hmc(
        "LQ",
        np.asarray(d_list), np.asarray(y_list), np.asarray(c_list),
        seed=101, n_draws=1000, n_chains=4, warmup=140,
    )
    assert diag["map_optimizer_success"] is True
    assert diag["n_divergences"] == 0
    assert diag["split_rhat_max"] <= 1.02
    assert diag["bulk_ess_min"] >= 400.0
    assert diag["tail_ess_min"] >= 400.0
    assert diag["e_bfmi_min"] >= 0.30

    sig_draws = np.exp(draws[:, 3])
    tau_draws = np.exp(draws[:, 4])
    for val, arr in (
        (a_true, draws[:, 0]), (b_true, draws[:, 1]),
        (sig_true, sig_draws), (tau_true, tau_draws),
    ):
        q025, q975 = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
        assert q025 <= val <= q975, f"{val} not in [{q025}, {q975}]"


def test_direct_vs_derived_and_sherman_morrison_cluster_loglik() -> None:
    """Direct SF is isolated from derived alpha/beta; O(m_e) LL matches exact MVN to <1e-10."""
    recs = [
        _make_rec(0, exp="e0", doi="d0", cell="A549", dose=2.0, sf=0.5),
        _make_rec(1, exp="e1", doi="d1", cell="A549", dose=None, sf=None, alpha=0.3, beta=0.03),
    ]
    direct, derived = split_direct_vs_derived_records(recs)
    assert len(direct) == 1 and len(derived) == 1

    r_np = np.array([0.1, -0.2, 0.05, 0.3, -0.15])
    c_np = np.array([0, 0, 0, 1, 1])
    sig, tau = 0.12, 0.18
    ll_sm = float(torch.sum(cluster_gaussian_loglik(
        torch.tensor(r_np, dtype=torch.float64),
        torch.tensor(c_np, dtype=torch.int64),
        2, torch.tensor(sig, dtype=torch.float64), torch.tensor(tau, dtype=torch.float64),
    )).item())
    ll_ref = 0.0
    for cid in (0, 1):
        rc = r_np[c_np == cid]
        m = rc.size
        cov = (sig ** 2) * np.eye(m) + (tau ** 2) * np.ones((m, m))
        ll_ref += float(multivariate_normal.logpdf(rc, mean=np.zeros(m), cov=cov))
    assert abs(ll_sm - ll_ref) < 1e-10


def test_strict_protocol_a_and_protocol_c_splits() -> None:
    """Protocol A blocks by year (train_max < val_min); zero regex scraping; C cell-line holdout."""
    assert _extract_year("{}") is None
    assert _extract_year('{"pub_year": 2015}') == 2015

    recs = [
        _make_rec(
            i, exp=f"e{i}", doi=f"doi{i}", cell=f"C{i % 6}",
            dose=2.0, sf=0.5, year=2000 + (i % 6),
        )
        for i in range(30)
    ]
    splits_a, meta_a = protocol_a_chronological_splits(recs, n_splits=3)
    assert meta_a["protocol"] == "Protocol_A_Year_Blocked_Verified_Subset_Only"
    assert len(splits_a) == 3
    for c in meta_a["split_cutoff_years"]:
        assert c["train_max_year"] < c["val_min_year"]

    # Force >25% hub via shared cell line -> honest fallback name
    hub_recs = [
        _make_rec(i, exp=f"e{i}", doi=f"doi{i}", cell="SHARED_CELL", dose=2.0, sf=0.5)
        for i in range(10)
    ]
    _, meta_c = protocol_c_grouped_folds(hub_recs, n_folds=5)
    assert meta_c["protocol"] == "Protocol_C_Fallback_Experiment_DOI_Grouped_No_CellLine_Holdout"

    cl_folds, _ = protocol_c_cellline_holdout(recs, n_folds=3)
    for tr, va in cl_folds:
        tr_cells = {recs[i].cell_line_or_cohort for i in tr}
        va_cells = {recs[i].cell_line_or_cohort for i in va}
        assert tr_cells.isdisjoint(va_cells)


def test_chain_aware_binary_mcse_and_zero_event_bound() -> None:
    """Autocorrelated binary chains yield larger MCSE than i.i.d.; k=0 gives nonzero upper bound."""
    # Highly autocorrelated alternating blocks in 4 chains
    ac_chain = np.tile(np.concatenate([np.ones(25), np.zeros(25)]), 5)
    mat_ac = np.stack([ac_chain] * 4, axis=0)
    st_ac = compute_chain_binary_mcse(mat_ac)
    iid_mcse = math.sqrt(0.5 * 0.5 / mat_ac.size)
    assert st_ac["ess_binary"] < mat_ac.size
    assert st_ac["mcse_ess"] > iid_mcse

    st_zero = compute_chain_binary_mcse(np.zeros((4, 250)))
    assert st_zero["p_hat"] == 0.0
    assert st_zero["ci95_high"] > 0.0
    assert st_zero["mcse_effective"] > 0.0
