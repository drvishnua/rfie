"""Sprint R1 remediation tests (SCI-10, 21, 22, 27, 28, 29, 36, 38, 39, 40)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from rfie.ledger.schedule_vault import ScheduleRecord, ScheduleVault
from rfie.physics import load_site_kinetics_dict
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda
from rfie.search.lens3_isotcp import solve_dynamic_isotcp_schedule
from rfie.search.map_elites_and_cvx import (
    run_convex_benchmark_all_configs,
    run_map_elites_config_domain,
)
from rfie.search.nsga3_utils import approx_normalized_hypervolume_qmc, sbx_pair
from rfie.search.tier2_eval import ConfigGpuContext
from rfie.search.tier2_init import standard_clinical_genome


def test_impulse_transfer_perturbation_nonzero_error() -> None:
    """Perturbing eta_transfer != 1.0 must produce max_impulse_transfer_err > 0."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kin = load_site_kinetics_dict()["HNSCC"]
    d = torch.tensor([[2.0, 2.0, 2.0]], dtype=torch.float64, device=dev)
    t = torch.tensor([[0.0, 24.0, 48.0]], dtype=torch.float64, device=dev)
    dr = torch.full_like(d, 360.0)
    m = torch.ones_like(d, dtype=torch.bool)
    s_idx = torch.zeros((1,), dtype=torch.int64, device=dev)
    kw: dict[str, Any] = dict(
        n0=torch.tensor([kin.n0_default], dtype=torch.float64, device=dev),
        alpha_s=torch.tensor([kin.alpha_s], dtype=torch.float64, device=dev),
        rho_t_gy=torch.tensor([kin.rho_t_gy], dtype=torch.float64, device=dev),
        t_k_h=torch.tensor([kin.t_k_h], dtype=torch.float64, device=dev),
        t_eff_h=torch.tensor([kin.t_eff_h], dtype=torch.float64, device=dev),
        t_half_t_h=torch.tensor([kin.t_half_t_h], dtype=torch.float64, device=dev),
        oer_alpha=torch.tensor([kin.oer_alpha], dtype=torch.float64, device=dev),
        oer_beta=torch.tensor([kin.oer_beta], dtype=torch.float64, device=dev),
        f_s0=torch.tensor([kin.f_s0], dtype=torch.float64, device=dev),
        f_r0=torch.tensor([kin.f_r0], dtype=torch.float64, device=dev),
        f_h0=torch.tensor([kin.f_h0], dtype=torch.float64, device=dev),
    )
    r_exact = simulate_tumor_ode_batched_params_cuda(
        d, t, dr, m, s_idx, kin, eta_transfer=1.0, **kw
    )
    r_pert = simulate_tumor_ode_batched_params_cuda(
        d, t, dr, m, s_idx, kin, eta_transfer=0.85, **kw
    )
    assert r_exact.max_impulse_transfer_err < 1e-12
    assert r_pert.max_impulse_transfer_err > 1e-4


def test_convex_oar_bed_qp_verified_kkt_pd_and_no_infeasible_312gy() -> None:
    """Convex OAR-BED QP checks PD Hessian, KKT, primal feasibility, & excludes invalid optima."""
    res = run_convex_benchmark_all_configs(None, smoke=True)
    assert res["benchmark_scope"] == (
        "RESTRICTED_FIXED_N_FIXED_TOTAL_DOSE_CONVEX_OAR_BED_QP_EQUAL_DOSE_SANITY_CHECK_NOT_GLOBAL_OPTIMUM"
    )
    assert "scipy.optimize.SLSQP==" in res["solver"]
    for cfg in res["configs"].values():
        assert cfg["hessian_min_eig"] > 0.0
        assert cfg["primal_violation"] <= 1e-6
        assert cfg["kkt_residual"] <= 1e-5
        if not cfg["is_feasible"]:
            assert cfg["status"] == "INFEASIBLE_OR_UNCONVERGED"
            assert cfg["included_in_reference_optima"] is False
            assert cfg["convex_total_dose_gy"] is None
        else:
            assert cfg["status"] == "VERIFIED_CONVEX_QP_FEASIBLE"
            assert cfg["included_in_reference_optima"] is True


def test_qmc_sobol_hypervolume_low_se() -> None:
    """Sobol QMC hypervolume (m_pow=15 -> 32,768 pts) is deterministic with small hv_se."""
    rng = np.random.default_rng(7)
    objs = rng.uniform(0.0, 0.5, size=(32, 6))
    objs[:, 0] = rng.uniform(-5.0, 2.0, size=32)
    objs[:, -1] = rng.uniform(10.0, 40.0, size=32)
    cv = np.zeros(32, dtype=np.float64)
    hv1, se1 = approx_normalized_hypervolume_qmc(objs, cv, m_pow=15)
    hv2, se2 = approx_normalized_hypervolume_qmc(objs, cv, m_pow=15)
    assert 0.0 < hv1 < 1.0
    assert abs(hv1 - hv2) < 1e-12
    assert se1 < 5e-3 and abs(se1 - se2) < 1e-12


def test_canonical_sbx_symmetry_and_spread() -> None:
    """Canonical SBX (eta_c=15) preserves parent midpoint symmetry & concentrates spread."""
    rng = np.random.default_rng(123)
    p1 = np.full(2000, 2.0)
    p2 = np.full(2000, 6.0)
    c1, c2 = sbx_pair(p1, p2, 0.5, 8.0, rng, eta_c=15.0)
    assert np.all((c1 >= 0.5) & (c1 <= 8.0))
    assert np.all((c2 >= 0.5) & (c2 <= 8.0))
    mid = 0.5 * (c1 + c2)
    assert abs(float(np.mean(mid)) - 4.0) < 1e-10
    assert float(np.std(c1)) < 2.0


def test_map_elites_rejects_poisoned_infeasible_seed() -> None:
    """MAP-Elites must re-evaluate imported seeds and reject infeasible poisoned rows."""
    dev = torch.device("cpu")
    ctx = ConfigGpuContext("3_PROSTATE", None, dev)
    poisoned_id = "poisoned_18gy_infeasible_seed"
    n_fx = 39
    poisoned_row = {
        "schedule_id": poisoned_id,
        "site_config": "3_PROSTATE",
        "domain": "primary_le_8Gy",
        "d": [18.0] * n_fx,
        "t": [24.0 * i for i in range(n_fx)],
        "dr": [360.0] * n_fx,
        "p_plus_indep": 0.999999,
        "log10_n_surv": -100.0,
        "max_oar_ntcp": 0.0,
        "ott_days": 38.0,
        "tcp_eot": 1.0,
    }
    res = run_map_elites_config_domain(
        ctx, "primary_le_8Gy", [poisoned_row], [], batch_size=8, n_batches=1
    )
    assert res["rejected_infeasible_seeds"] >= 1
    if res["top_champion"] is not None:
        assert res["top_champion"]["schedule_id"] != poisoned_id


def test_lens3_estimand_regime_split() -> None:
    """Lens 3 tags ISO_TCP_EOT vs ISO_SURVIVOR_BURDEN_LOG10_NSURV & nominal regime."""
    r_3 = solve_dynamic_isotcp_schedule(
        "3_PROSTATE", "std", standard_clinical_genome("3_PROSTATE")
    )
    r_4 = solve_dynamic_isotcp_schedule(
        "4_GBM", "std", standard_clinical_genome("4_GBM")
    )
    assert r_3["estimand_regime"] == "ISO_TCP_EOT"
    assert r_4["estimand_regime"] == "ISO_SURVIVOR_BURDEN_LOG10_NSURV"
    assert r_4["log10_tcp_std"] < -1.0
    assert r_3["uncertainty_regime"] == (
        "NOMINAL_FIXED_MLE_EXPLORATORY_SEARCH_NOT_POSTERIOR_VALIDATED"
    )


def test_schedule_vault_semantic_roundtrip_crash_dedup_and_manifest(tmp_path: Path) -> None:
    """Verify ScheduleVault round-trip parity, crash recovery, dedup, & manifest SHA-256."""
    v_dir = tmp_path / "vault_r1"
    v = ScheduleVault(v_dir, flush_every=10)
    r1 = ScheduleRecord.from_schedule(
        doses=[2.0, 2.0, 2.0], t_starts_h=[0.0, 24.0, 48.0], dose_rates_gy_h=[360.0] * 3,
        site_config="3_PROSTATE", lens="tier2_nsga3", domain="primary_le_8Gy",
        is_feasible=True, rejection_reason="", tcp_eot=0.712345,
        p_plus_indep=0.654321, max_oar_ntcp=0.041234,
    )
    v.append(r1)
    v.append(r1)  # duplicate schedule_id
    v.flush()
    cm = v.export_committed_manifest()
    v.close()

    # Simulate orphan uncommitted crash chunk directory
    orphan = v_dir / "tx_crash_999999" / "site_config=3_PROSTATE" / "lens=tier2_nsga3"
    orphan.mkdir(parents=True, exist_ok=True)
    (orphan / "part.parquet").write_bytes(b"CORRUPTED_BYTES")

    v2 = ScheduleVault(v_dir, flush_every=10)
    summ = v2.query_summary()
    assert summ["total_rows"] == 2
    assert summ["unique_schedule_ids"] == 1
    v2.close()

    # Readback exact value parity & manifest SHA-256 verification
    part_files = list(v_dir.rglob("part.parquet"))
    committed_parts = [p for p in part_files if "tx_crash_999999" not in str(p)]
    assert len(committed_parts) == 1
    tbl = pq.read_table(committed_parts[0])
    assert abs(float(tbl["tcp_eot"][0].as_py()) - 0.712345) < 1e-12
    assert abs(float(tbl["p_plus_indep"][0].as_py()) - 0.654321) < 1e-12
    assert len(cm["committed_chunks"]) == 1
    file_sha = cm["committed_chunks"][0]["files"][0]["sha256"]
    assert file_sha == hashlib.sha256(committed_parts[0].read_bytes()).hexdigest()
    assert len(cm["vault_merkle_sha256"]) == 64
