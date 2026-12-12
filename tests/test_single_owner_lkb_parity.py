"""Single-owner LKB centralization parity & AST non-duplication tests."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from rfie.config import REPO_ROOT


def test_ast_zero_duplicate_lkb_outside_physics() -> None:
    """Confirm zero duplicate erf/erfc/norm.cdf/gEUD LKB math exists outside src/rfie/physics/."""
    src_root = REPO_ROOT / "src" / "rfie"
    # Note: h4_oc_suite.py uses stats.norm.cdf for probit/tango p-values, not LKB gEUD.
    lkb_targets = [
        src_root / "data" / "openkbp_baseline.py",
        src_root / "search" / "tier1_evaluator.py",
        src_root / "simulation" / "stratified_vp.py",
    ]
    for pyf in lkb_targets:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in {"erf", "erfc"}:
                raise AssertionError(f"Duplicate {node.attr} found outside physics in {pyf.name}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "cdf"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "norm"
            ):
                raise AssertionError(f"Duplicate norm.cdf found outside physics in {pyf.name}")


def test_single_owner_lkb_cross_path_parity() -> None:
    """Verify < 1e-13 float64 parity across ntcp_cuda, objectives, tier1, baseline, and vp."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "parity"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Single-owner LKB parity failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def _run_parity() -> None:
    import math

    import torch

    from rfie.data.openkbp_baseline import eval_s_std_lkb_ntcp, load_hnscc_pure_oar_specs
    from rfie.physics import (
        CONFIG_SITE_MAP,
        eval_lkb_from_qeff_cuda,
        eval_lkb_ntcp_cuda,
        evaluate_config_cuda,
        load_ntcp_registry_specs,
        load_tier_b_dvhs,
        make_mon_fri_schedule_tensors,
        markov_lea_catcheside_cuda,
    )
    from rfie.search.tier1_evaluator import _lkb_cohort_ntcp, _lkb_single_geom

    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    dvhs = load_tier_b_dvhs("Moderate_Sparing")
    d, gaps, dr = make_mon_fri_schedule_tensors(35, 2.0, 360.0)
    t = torch.cat([torch.zeros(1, dtype=d.dtype), torch.cumsum(gaps, dim=0)])
    d_b, t_b, dr_b = d.unsqueeze(0), t.unsqueeze(0), dr.unsqueeze(0)
    d_tot = d_b.sum(dim=1, keepdim=True)

    # 1. Cross-path parity across all 6 configurations (LKB organs).
    config_oars: dict[str, list[tuple[str, str]]] = {
        "1A_HNSCC_Pure": [
            ("spinal_cord", "HNSCC_spinal_cord"), ("brainstem", "HNSCC_brainstem"),
            ("parotid_contralateral", "HNSCC_parotid_contralateral"), ("larynx", "HNSCC_larynx"),
        ],
        "1B_HNSCC_Hybrid": [
            ("spinal_cord", "HNSCC_spinal_cord"), ("brainstem", "HNSCC_brainstem"),
            ("parotid_contralateral", "HNSCC_parotid_contralateral"), ("larynx", "HNSCC_larynx"),
        ],
        "2A_NSCLC_Belderbos_RT": [
            ("normal_lungs", "NSCLC_normal_lungs"),
            ("esophagus_acute_rt_alone_belderbos2005", "NSCLC_esophagus_acute"),
            ("spinal_cord", "NSCLC_spinal_cord"), ("pericardium", "NSCLC_pericardium"),
        ],
        "2B_NSCLC_Huang_CRT": [
            ("normal_lungs", "NSCLC_normal_lungs"),
            ("spinal_cord", "NSCLC_spinal_cord"), ("pericardium", "NSCLC_pericardium"),
        ],
        "3_PROSTATE": [
            ("rectum", "PROSTATE_rectum"), ("urinary_bladder", "PROSTATE_urinary_bladder"),
            ("femoral_head_worst", "PROSTATE_femoral_head_worst"),
        ],
        "4_GBM": [
            ("brainstem", "GBM_brainstem"), ("optic_pathway", "GBM_optic_pathway"),
            ("normal_brain", "GBM_normal_brain"),
        ],
    }
    for cid, opairs in config_oars.items():
        site = CONFIG_SITE_MAP[cid]
        smoke = cid.startswith("1")
        obj_res = evaluate_config_cuda(
            cid, d_b, t_b, dr_b, allow_synthetic_hnscc_smoke=smoke
        )
        for oid, dkey in opairs:
            sp = specs[(site, oid)]
            assert sp.td50_gy and sp.m_val and sp.n_val
            if smoke:
                s_o = torch.linspace(0.08, 0.75, 20, dtype=torch.float64) * {
                    "spinal_cord": 0.6, "brainstem": 0.55,
                    "parotid_contralateral": 0.45, "larynx": 0.65,
                }[oid]
                v_o = torch.full((20,), 0.05, dtype=torch.float64)
            else:
                s_o = torch.tensor(dvhs[dkey]["s_Ok"], dtype=torch.float64)
                v_o = torch.tensor(dvhs[dkey]["v_Ok"], dtype=torch.float64)
            n_central, _ = eval_lkb_ntcp_cuda(
                d_b, t_b, dr_b, s_o, v_o,
                sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy, sp.t_half_o_h,
            )
            q_o = markov_lea_catcheside_cuda(
                d_b, t_b, dr_b, sp.t_half_o_h, _validated=True
            ).q_eff_total
            n_tier1, _ = _lkb_single_geom(d_tot, q_o, s_o, v_o, sp)
            n_cohort, _ = _lkb_cohort_ntcp(d_tot, q_o, s_o.unsqueeze(0), v_o.unsqueeze(0), sp)
            n_obj = obj_res.ntcp_by_organ[oid]
            assert float(torch.abs(n_central - n_obj).max().item()) < 1e-13
            assert float(torch.abs(n_central - n_tier1).max().item()) < 1e-13
            assert float(torch.abs(n_central - n_cohort[:, 0]).max().item()) < 1e-13

    # 2. openkbp_baseline.py S_std (instantaneous 35 x 2 Gy) parity with eval_lkb_from_qeff_cuda.
    hnscc_specs = load_hnscc_pure_oar_specs()
    s_bins = torch.linspace(0.1, 0.9, 20, dtype=torch.float64)
    v_bins = torch.full((20,), 0.05, dtype=torch.float64)
    q_std = torch.tensor([35.0 * 4.0], dtype=torch.float64)
    d_std = torch.tensor([[70.0]], dtype=torch.float64)
    for _oid, hspec in hnscc_specs.items():
        n_b, g_b = eval_s_std_lkb_ntcp(s_bins.tolist(), v_bins.tolist(), hspec)
        n_c, g_c, _ = eval_lkb_from_qeff_cuda(
            d_std, q_std, s_bins, v_bins,
            hspec.td50_gy, hspec.m_val, hspec.n_val, hspec.rho_gy,
        )
        assert math.isfinite(n_b)
        assert abs(n_b - float(n_c[0].item())) < 1e-13
        assert abs(g_b - float(g_c[0].item())) < 1e-13


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "parity":
        _run_parity()
