"""Fast deterministic unit and smoke tests for Phase 3 Step 2 (Tier 2 + Lens 3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from rfie.config import REPO_ROOT
from rfie.physics import (
    eval_lkb_from_qeff_cuda,
    load_ntcp_registry_specs,
    markov_lea_catcheside_cuda,
)
from rfie.search.arm0_and_lens2 import (
    _OPENKBP_OARS,
    OpenKbpHnsccCohort,
    compute_s_std_n31_n47_indices,
    load_openkbp_hnscc_cohort,
)
from rfie.search.lens3_isotcp import solve_dynamic_isotcp_schedule
from rfie.search.map_elites_and_cvx import (
    compute_behavioral_cell,
    is_better_archive_entry,
    run_convex_benchmark_all_configs,
    run_map_elites_config_domain,
)
from rfie.search.nsga3_search import run_nsga3_config_domain
from rfie.search.nsga3_utils import constrained_non_dominated_sort
from rfie.search.tier2_eval import ConfigGpuContext, evaluate_batch_for_config
from rfie.search.tier2_init import (
    init_nsga3_population,
    load_verified_tier1_seeds,
    pack_genomes_padded,
    project_genome,
    standard_clinical_genome,
)

_SEEDS_PARQUET = REPO_ROOT / "results" / "phase3" / "tier1_pareto_seeds.parquet"
_OPENKBP_PARQUET = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet"


def test_load_verified_tier1_seeds_tamper_and_valid(tmp_path: Path) -> None:
    """load_verified_tier1_seeds must fail loudly on SHA-256 mismatch and pass on locked file."""
    bad_lock = tmp_path / "bad_lock.json"
    orig_lock = json.loads(
        (REPO_ROOT / "results" / "phase3" / "tier2_init_lock.json").read_text(encoding="utf-8")
    )
    orig_lock["seed_sha256"] = "0" * 64
    bad_lock.write_text(json.dumps(orig_lock), encoding="utf-8")
    if _SEEDS_PARQUET.is_file():
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            load_verified_tier1_seeds(bad_lock)
        lock, rows = load_verified_tier1_seeds()
        assert len(rows) == int(lock["seed_row_count"]) == 57_855
    else:
        with pytest.raises(RuntimeError, match="Missing Tier 1 seed Parquet"):
            load_verified_tier1_seeds(bad_lock)


def test_deterministic_init_domain_isolation_and_non_pooling() -> None:
    """Repeated init with same seed is identical; Primary <= 8 Gy and Exploratory > 8 Gy."""
    synth_seeds: list[dict[str, Any]] = []
    for cfg in ("1A_HNSCC_Pure", "3_PROSTATE"):
        for dom, d_val in (("primary_le_8Gy", 4.0), ("exploratory_gt_8Gy", 10.0)):
            g = project_genome(
                np.full(5, d_val), np.full(4, 24.0), np.full(5, 360.0), dom
            )
            synth_seeds.append({
                "schedule_id": f"{cfg}_{dom}_{g.schedule_id()}",
                "site_config": cfg, "domain": dom, "n_active": g.n_active,
                "ott_days": 5.0, "max_dose_gy": d_val, "tcp_eot": 0.5,
                "log10_n_surv": -0.3, "p_plus_indep": 0.4, "max_oar_ntcp": 0.1,
                "feasible_frac_78": 0.5,
                "d": g.doses.tolist(), "t": g.to_start_times().tolist(),
                "dr": g.dose_rates.tolist(),
            })

    p1 = init_nsga3_population("3_PROSTATE", "primary_le_8Gy", 42, synth_seeds, pop_size=32)
    p2 = init_nsga3_population("3_PROSTATE", "primary_le_8Gy", 42, synth_seeds, pop_size=32)
    assert [g.schedule_id() for g in p1] == [g.schedule_id() for g in p2]
    assert all(float(np.max(g.doses)) <= 8.0 for g in p1)

    p_exp = init_nsga3_population("3_PROSTATE", "exploratory_gt_8Gy", 42, synth_seeds, pop_size=32)
    assert all(8.0 < float(np.max(g.doses)) <= 18.0 for g in p_exp)


def test_log10_nsurv_pareto_pressure_on_gbm_tcp_zero() -> None:
    """Higher-kill GBM schedule strictly dominates lower-kill even when both have TCP_EoT==0."""
    # obj0 = log10(N_surv), obj1..3 = NTCPs, obj4 = OTT
    objs = np.array([
        [6.5, 0.002, 0.002, 0.002, 25.0],
        [4.2, 0.002, 0.002, 0.002, 25.0],  # strictly lower log10(N_surv)
    ], dtype=np.float64)
    cv = np.array([0.0, 0.0], dtype=np.float64)
    fronts = constrained_non_dominated_sort(objs, cv)
    assert fronts[0] == [1]


def test_map_elites_800_cells_overflow_and_order_invariance() -> None:
    """Verify Bin 8 gap overflow (> 196 h) and insertion-order-invariant tie-breaking."""
    d = np.array([4.0, 4.0, 4.0], dtype=np.float64)
    dr = np.full(3, 360.0, dtype=np.float64)
    t_overflow = np.array([0.0, 24.0, 260.0], dtype=np.float64)  # gap > 196 h
    cell = compute_behavioral_cell(d, t_overflow, dr)
    assert 0 <= cell[0] <= 9 and 0 <= cell[1] <= 9 and cell[2] == 7

    e_a = {
        "schedule_id": "aaaa", "is_feasible": True, "p_plus_indep": 0.7,
        "log10_n_surv": -1.0, "max_oar_ntcp": 0.1, "ott_days": 20.0,
    }
    e_b = {
        "schedule_id": "bbbb", "is_feasible": True, "p_plus_indep": 0.7,
        "log10_n_surv": -1.0, "max_oar_ntcp": 0.1, "ott_days": 20.0,
    }
    assert is_better_archive_entry(e_a, e_b) is True
    assert is_better_archive_entry(e_b, e_a) is False


def test_smoke_nsga3_convex_and_lens3_isotcp() -> None:
    """Run tiny smoke NSGA-III + MAP-Elites + Convex + Lens 3 dynamic iso-TCP."""
    dev = torch.device("cpu")
    ctx = ConfigGpuContext("3_PROSTATE", None, dev)
    n_res = run_nsga3_config_domain(
        ctx, "primary_le_8Gy", [], seeds=(42,), pop_size=12, min_gen=1, max_gen=2
    )
    assert n_res["gens_run"] == 2
    me_res = run_map_elites_config_domain(
        ctx, "primary_le_8Gy", [], n_res["elites"], batch_size=16, n_batches=1
    )
    assert me_res["occupied_cells"] >= 1

    g_front = project_genome(
        np.linspace(8.0, 4.0, 5), np.full(4, 48.0), np.full(5, 360.0), "primary_le_8Gy"
    )
    iso = solve_dynamic_isotcp_schedule("3_PROSTATE", "front_loaded", g_front, device=dev)
    assert abs(float(iso["delta_tcp_eot"])) <= 0.005

    if _OPENKBP_PARQUET.is_file():
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "run_phase3_step2_tier2.py"), "--smoke"],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Smoke runner failed:\n{proc.stdout}\n{proc.stderr}"
    else:
        cvx = run_convex_benchmark_all_configs(None, device=dev)
        assert "3_PROSTATE" in cvx["configs"]


def test_tier2_eval_broadcasts_openkbp_3d_and_tier_b_all_6_configs() -> None:
    """Verify B=8 evaluation broadcasts cleanly on all 6 configs & matches LKB < 1e-13."""
    dev = torch.device("cpu")
    if _OPENKBP_PARQUET.is_file():
        cohort = load_openkbp_hnscc_cohort(_OPENKBP_PARQUET, device=dev)
    else:
        s_base = torch.linspace(0.05, 0.35, 20, dtype=torch.float64)[None, :].repeat(78, 1)
        v_base = torch.full((78, 20), 0.05, dtype=torch.float64)
        cohort = OpenKbpHnsccCohort(
            case_ids=[f"pt_{i}" for i in range(78)],
            s_by_oar={o: s_base.clone() for o in _OPENKBP_OARS},
            v_by_oar={o: v_base.clone() for o in _OPENKBP_OARS},
            d003cc_s_by_oar={o: torch.full((78,), 0.35, dtype=torch.float64)
                             for o in ("spinal_cord", "brainstem")},
            median_case_idx=39,
        )

    genomes = [standard_clinical_genome("1A_HNSCC_Pure")] + [
        project_genome(np.full(5 + i, 3.0 + 0.5 * i), np.full(4 + i, 24.0),
                       np.full(5 + i, 360.0), "primary_le_8Gy")
        for i in range(7)
    ]
    dp, tp, drp, mp = pack_genomes_padded(genomes)
    for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
                "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM"):
        ctx = ConfigGpuContext(cid, cohort if "HNSCC" in cid else None, dev)
        ev = evaluate_batch_for_config(ctx, dp, tp, drp, mp)
        assert ev["objs"].shape[0] == 8
        assert np.all(np.isfinite(ev["objs"]))

    # Exact float64 parity (< 1e-13) against direct eval_lkb_from_qeff_cuda on 1A & 1B.
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    idx31, _ = compute_s_std_n31_n47_indices(cohort, specs, dev)
    d_t = torch.tensor(dp, dtype=torch.float64, device=dev)
    t_t = torch.tensor(tp, dtype=torch.float64, device=dev)
    dr_t = torch.tensor(drp, dtype=torch.float64, device=dev)
    m_t = torch.tensor(mp, dtype=torch.bool, device=dev)
    d_tot = (d_t * m_t.to(torch.float64)).sum(dim=1, keepdim=True)
    for cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        ctx = ConfigGpuContext(cid, cohort, dev)
        ev = evaluate_batch_for_config(ctx, dp, tp, drp, mp)
        for oi, oid in enumerate(_OPENKBP_OARS):
            sp = specs[("HNSCC", oid)]
            assert sp.td50_gy and sp.m_val and sp.n_val
            q = markov_lea_catcheside_cuda(
                d_t, t_t, dr_t, sp.t_half_o_h, mask=m_t, _validated=True
            ).q_eff_total
            nt_ref, _, _ = eval_lkb_from_qeff_cuda(
                d_tot.unsqueeze(-1), q.unsqueeze(-1),
                cohort.s_by_oar[oid].unsqueeze(0), cohort.v_by_oar[oid].unsqueeze(0),
                sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy,
            )
            mean31_ref = nt_ref[:, idx31].mean(dim=1).cpu().numpy()
            assert np.max(np.abs(ev["objs"][:, 1 + oi] - mean31_ref)) < 1e-13


def test_vectorized_deb_sort_matches_scalar_reference() -> None:
    """Verify vectorized Deb non-dominated sorting matches scalar reference 100%."""
    rng = np.random.default_rng(777)
    n, m = 96, 6
    objs = rng.uniform(0.0, 1.0, size=(n, m))
    cv = np.where(rng.random(n) < 0.65, 0.0, rng.uniform(0.01, 0.5, size=n))

    dom_cnt = np.zeros(n, dtype=np.int32)
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    ref_fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(p + 1, n):
            fp, fq = cv[p] <= 0.0, cv[q] <= 0.0
            if fp and not fq:
                pq, qp = True, False
            elif fq and not fp:
                pq, qp = False, True
            elif not fp and not fq:
                pq, qp = bool(cv[p] < cv[q]), bool(cv[q] < cv[p])
            else:
                pq = bool(np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q]))
                qp = bool(np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p]))
            if pq:
                dom_sets[p].append(q)
                dom_cnt[q] += 1
            elif qp:
                dom_sets[q].append(p)
                dom_cnt[p] += 1
        if dom_cnt[p] == 0:
            ref_fronts[0].append(p)
    i = 0
    while ref_fronts[i]:
        nxt: list[int] = []
        for p in ref_fronts[i]:
            for q in dom_sets[p]:
                dom_cnt[q] -= 1
                if dom_cnt[q] == 0:
                    nxt.append(q)
        i += 1
        ref_fronts.append(nxt)
    ref_clean = [sorted(f) for f in ref_fronts if f]

    vec_fronts = [sorted(f) for f in constrained_non_dominated_sort(objs, cv)]
    assert vec_fronts == ref_clean
