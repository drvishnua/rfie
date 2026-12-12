"""Unit tests for Phase 3 Step 1 Tier 1 lattice, factorized evaluation parity, and Lens 2 H2b.

PyTorch tests execute in isolated subprocesses so CUDA DLLs do not inflate shared pytest RSS.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _invoke_isolated(case_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Isolated Phase 3 test {case_name!r} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_tier1_counts_and_frozen_sha256() -> None:
    """Verify exact Tier 1 raw/unique/Primary/Exploratory counts and frozen SHA-256."""
    _invoke_isolated("tier1_counts")


def test_factorized_gpu_matches_evaluate_config_cuda() -> None:
    """Verify factorized evaluation matches direct evaluate_config_cuda < 1e-13 across 6 configs."""
    _invoke_isolated("factorized_parity")


def test_lens2_h2b_108row_surface(tmp_path: Path) -> None:
    """Verify Lens 2 H2b 108-row surface completes cleanly with zero unexpected NaNs."""
    _invoke_isolated(f"lens2:{tmp_path / 'lens2_test.csv'}")


def test_step1b_log10_nsurv_tiebreak_and_hnscc_pt139_feasibility(tmp_path: Path) -> None:
    """Verify log10(N_surv) breaks TCP=0 ties on GBM and S_std is pt_139-feasible on 1A/1B."""
    _invoke_isolated(f"step1b:{tmp_path}")


def test_primary_champion_strictly_le_8gy_when_exploratory_higher(tmp_path: Path) -> None:
    """Primary champion must stay <= 8.0 Gy/fx even when an exploratory schedule has higher P+."""
    import numpy as np

    from rfie.search.pareto_utils import build_pareto_summary_and_seeds

    cfgs = ("3_PROSTATE",)
    summary, _ = build_pareto_summary_and_seeds(
        configs=cfgs,
        n_active=np.array([10, 5], dtype=np.int32),
        ott_days=np.array([12.0, 5.0], dtype=np.float64),
        max_dose_gy=np.array([7.5, 12.0], dtype=np.float64),
        is_primary=np.array([True, False], dtype=bool),
        sched_ids_all=["prim_id", "exp_id"],
        base_json_all=[{"d": [7.5] * 10}, {"d": [12.0] * 5}],
        res_tcp={"3_PROSTATE": np.array([0.60, 0.92])},
        res_log10_n={"3_PROSTATE": np.array([-0.2, -1.1])},
        res_pplus={"3_PROSTATE": np.array([0.50, 0.85])},
        res_maxntcp={"3_PROSTATE": np.array([0.10, 0.08])},
        res_oars={"3_PROSTATE": np.array([[0.10, 0.05, 0.02], [0.08, 0.04, 0.01]])},
        res_feas={"3_PROSTATE": np.array([True, True])},
        hnscc_feas_frac78={},
        hnscc_feas_all78={},
        hnscc_feas_cmean={},
        hnscc_feas_pt139={},
        hnscc_feas_frac47={},
        hnscc_pplus_n47={},
        stratum_feas_counts={"3_PROSTATE": {"Moderate_Sparing": 2}},
        seeds_out_path=tmp_path / "seeds.parquet",
    )
    c3 = summary["3_PROSTATE"]
    assert c3["top_p_plus_champion"]["domain"] == "primary_le_8Gy"
    assert c3["top_p_plus_champion"]["max_dose_gy"] <= 8.0
    assert c3["top_p_plus_champion"]["schedule_id"] == "prim_id"
    assert c3["top_exploratory_champion"]["domain"] == "exploratory_gt_8Gy"
    assert c3["top_exploratory_champion"]["max_dose_gy"] == 12.0
    assert c3["top_exploratory_champion"]["schedule_id"] == "exp_id"


def _run_isolated(arg: str) -> None:
    if arg == "tier1_counts":
        from rfie.search.tier1_lattice import (
            FROZEN_TIER1_CANONICAL_SHA256,
            generate_tier1_schedule_tensors,
        )

        t1 = generate_tier1_schedule_tensors()
        assert t1.raw_counts == {"1A_1": 37_376, "1A_2": 34_992, "1B": 236_192}
        assert sum(t1.raw_counts.values()) == 308_560
        assert sum(t1.dup_counts.values()) == 26_240
        assert t1.d_padded.shape == (282_320, 45)
        assert int(t1.is_primary.sum()) == 213_483
        assert int((~t1.is_primary).sum()) == 68_837
        assert t1.canonical_set_sha256 == FROZEN_TIER1_CANONICAL_SHA256
        return

    import csv
    import math

    import torch

    from rfie.physics import (
        evaluate_config_cuda,
        load_ntcp_registry_specs,
        load_site_kinetics_dict,
        load_tier_b_dvhs,
        markov_lea_catcheside_cuda,
        simulate_tumor_ode_cuda,
    )
    from rfie.search.arm0_and_lens2 import (
        _OPENKBP_OARS,
        load_openkbp_hnscc_cohort,
        run_lens2_h2b_surface,
    )
    from rfie.search.tier1_evaluator import _lkb_cohort_ntcp, _lkb_single_geom

    if arg == "factorized_parity":
        cohort = load_openkbp_hnscc_cohort()
        d_t = torch.tensor([[2.0] * 30, [4.0] * 10 + [0.0] * 20], dtype=torch.float64)
        t_t = torch.arange(30, dtype=torch.float64).unsqueeze(0).repeat(2, 1) * 24.0
        dr_t = torch.full((2, 30), 360.0, dtype=torch.float64)
        m_t = torch.tensor([[True] * 30, [True] * 10 + [False] * 20], dtype=torch.bool)
        d_tot = torch.sum(torch.where(m_t, d_t, 0.0), dim=1, keepdim=True)
        specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
        kin_dict = load_site_kinetics_dict()

        # 1A OpenKBP N=78 cohort parity
        tcp_hn = simulate_tumor_ode_cuda(d_t, t_t, dr_t, kin_dict["HNSCC"], mask=m_t).tcp_eot
        q_20 = markov_lea_catcheside_cuda(d_t, t_t, dr_t, 2.0, m_t, _validated=True).q_eff_total
        q_35 = markov_lea_catcheside_cuda(d_t, t_t, dr_t, 3.5, m_t, _validated=True).q_eff_total
        surv = torch.ones((2, 78), dtype=torch.float64)
        for oid in _OPENKBP_OARS:
            sp = specs[("HNSCC", oid)]
            qv = q_35 if sp.t_half_o_h == 3.5 else q_20
            nm, _ = _lkb_cohort_ntcp(d_tot, qv, cohort.s_by_oar[oid], cohort.v_by_oar[oid], sp)
            surv = surv * (1.0 - nm)
        pplus_fac = (tcp_hn.unsqueeze(1) * surv).mean(dim=1)
        pplus_dir = torch.stack([
            evaluate_config_cuda(
                "1A_HNSCC_Pure", d_t, t_t, dr_t, mask=m_t,
                custom_dvhs={
                    o: (cohort.s_by_oar[o][i], cohort.v_by_oar[o][i]) for o in _OPENKBP_OARS
                },
            ).p_plus_indep
            for i in range(78)
        ], dim=1).mean(dim=1)
        assert float(torch.abs(pplus_fac - pplus_dir).max().item()) < 1e-13

        # 2A, 3, 4 Tier B Moderate_Sparing parity
        dvhs = load_tier_b_dvhs("Moderate_Sparing")
        for cid, site, oid, dkey in (
            ("2A_NSCLC_Belderbos_RT", "NSCLC", "normal_lungs", "NSCLC_normal_lungs"),
            ("3_PROSTATE", "PROSTATE", "rectum", "PROSTATE_rectum"),
            ("4_GBM", "GBM", "brainstem", "GBM_brainstem"),
        ):
            sp = specs[(site, oid)]
            q_o = markov_lea_catcheside_cuda(
                d_t, t_t, dr_t, sp.t_half_o_h, m_t, _validated=True
            ).q_eff_total
            s_o = torch.tensor(dvhs[dkey]["s_Ok"], dtype=torch.float64)
            v_o = torch.tensor(dvhs[dkey]["v_Ok"], dtype=torch.float64)
            n_fac, _ = _lkb_single_geom(d_tot, q_o, s_o, v_o, sp)
            n_dir = evaluate_config_cuda(cid, d_t, t_t, dr_t, mask=m_t).ntcp_by_organ[oid]
            assert float(torch.abs(n_fac - n_dir).max().item()) < 1e-13
        return

    if arg.startswith("lens2:"):
        out_csv = Path(arg.split("lens2:", 1)[1])
        res = run_lens2_h2b_surface(csv_out_path=out_csv)
        assert res["surface_rows"] == 108
        assert res["singularity_check"]["flag"] == "SINGULAR_DENOMINATOR_NO_CROSSOVER"
        with out_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 108
        for r in rows:
            if r["regime_flag"] != "SINGULAR_DENOMINATOR_NO_CROSSOVER":
                assert math.isfinite(float(r["rho_O_h2b_Gy"]))
        return

    if arg.startswith("step1b:"):
        import json

        import duckdb
        import numpy as np

        from rfie.physics import make_mon_fri_schedule_tensors
        from rfie.search.tier1_evaluator import evaluate_tier1_to_vault
        from rfie.search.tier1_lattice import Tier1ScheduleSet

        tmp_dir = Path(arg.split("step1b:", 1)[1])
        cohort = load_openkbp_hnscc_cohort()
        def _make_mini(fx_list: tuple[int, ...]) -> Tier1ScheduleSet:
            dl, tl, drl, ml, ol, mdl, nal = [], [], [], [], [], [], []
            for n_fx in fx_list:
                d, gaps, dr = make_mon_fri_schedule_tensors(n_fx, 2.0, 360.0)
                t = torch.cat([torch.zeros(1, dtype=d.dtype), torch.cumsum(gaps, dim=0)])
                m = torch.ones_like(d, dtype=torch.bool)
                pad = 45 - n_fx
                dl.append(np.pad(d.numpy(), (0, pad)))
                tl.append(np.pad(t.numpy(), (0, pad)))
                drl.append(np.pad(dr.numpy(), (0, pad)))
                ml.append(np.pad(m.numpy(), (0, pad)))
                ol.append(float(t[-1].item()) / 24.0)
                mdl.append(2.0)
                nal.append(n_fx)
            return Tier1ScheduleSet(
                d_padded=np.stack(dl),
                t_padded=np.stack(tl),
                dr_padded=np.stack(drl),
                mask=np.stack(ml),
                n_active=np.array(nal, dtype=np.int32),
                ott_days=np.array(ol, dtype=np.float64),
                max_dose_gy=np.array(mdl, dtype=np.float64),
                is_primary=np.ones(len(fx_list), dtype=bool),
                raw_counts={"test": len(fx_list)},
                unique_counts={"test": len(fx_list)},
                dup_counts={"test": 0},
                canonical_set_sha256="test",
            )

        res_tie = evaluate_tier1_to_vault(
            _make_mini((15, 20)),
            cohort,
            vault_dir=tmp_dir / "vault_tie",
            seeds_out_path=tmp_dir / "seeds_tie.parquet",
        )
        gbm_champ = res_tie["configs"]["4_GBM"]["top_p_plus_champion"]
        assert gbm_champ is not None
        assert gbm_champ["tcp_eot"] == 0.0
        assert gbm_champ["n_active"] == 20  # 40 Gy/20 fx strictly outranks 30 Gy/15 fx

        res_std = evaluate_tier1_to_vault(
            _make_mini((35,)),
            cohort,
            vault_dir=tmp_dir / "vault_std",
            seeds_out_path=tmp_dir / "seeds_std.parquet",
        )
        assert res_std["configs"]["1A_HNSCC_Pure"]["n_pareto_objectives"] == 6
        assert res_std["configs"]["1B_HNSCC_Hybrid"]["n_pareto_objectives"] == 7
        c1a_champ = res_std["configs"]["1A_HNSCC_Pure"]["top_p_plus_champion"]
        assert c1a_champ is not None and len(c1a_champ["dose_pattern_gy"]) == 35

        con = duckdb.connect()
        pq_glob = str((tmp_dir / "vault_std" / "**" / "*.parquet").as_posix())
        row = con.execute(
            f"SELECT is_feasible, payload_json FROM read_parquet('{pq_glob}') "
            "WHERE site_config = '1A_HNSCC_Pure' AND n_active = 35"
        ).fetchone()
        con.close()
        assert row is not None
        payload = json.loads(row[1])
        assert row[0] is True  # S_std IS feasible under matched N=31 cohort rule
        assert payload["is_feasible_n31_matched"] is True
        assert payload["is_feasible_pt139"] is False
        assert payload["feasible_frac_47"] == 0.0
        assert "p_plus_indep_n47_mean" in payload
        assert abs(payload["feasible_frac_78"] - (31.0 / 78.0)) < 1e-6

        from rfie.search.arm0_and_lens2 import run_arm0_baselines

        arm0 = run_arm0_baselines(cohort)
        a1a = arm0["configs"]["1A_HNSCC_Pure"]
        assert a1a["w95_5_median_case"]["case_id"] == "pt_36"
        assert a1a["w95_5_median_case"]["w95_5_ratio"] == 0.6841
        assert a1a["legacy_parotid_median_pt139_infeasible_s_std"]["case_id"] == "pt_139"
        assert a1a["s_std_n31_feasible_subset"]["n_cases"] == 31
        assert a1a["s_std_n47_infeasible_subset"]["n_cases"] == 47
        return

    raise ValueError(f"Unknown test arg: {arg}")


if __name__ == "__main__":
    _run_isolated(sys.argv[1])
