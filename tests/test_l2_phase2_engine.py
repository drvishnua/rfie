"""Deterministic unit tests for Level 2 Phase 2 engine modules."""

from __future__ import annotations

import math
import sys

import numpy as np
import torch

from rfie.config import REPO_ROOT

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_exhaustive_generator import (
    gen_halfgy_10gy_weekday,
    gen_int_6to15gy_weekday,
    gen_int_10gy_weekday,
)
from rfie.level2.l2_mpc_engine import check_l2_edic_ceiling
from rfie.level2.l2_physics_core import (
    JIN_BODY_VOLUME_CC,
    eval_g2m_anchored_batch,
    evaluate_l2_batch,
)
from rfie.physics.immune_extension import blood_fraction_factor


def test_exhaustive_block_a_exact_counts() -> None:
    """Block A1/A2/A3 produce exact exhaustive tuple counts (976, 10,451, 12,942)."""
    a1 = gen_int_10gy_weekday()
    assert len(a1) == 976
    assert len({tuple(sorted(x)) for x in a1}) == 28
    assert len(gen_halfgy_10gy_weekday()) == 10451
    assert len(gen_int_6to15gy_weekday()) == 12942


def test_jin_edic_itdv_exact_formula() -> None:
    """Verify exact Jin et al. F_blood(45) == 0.7475 and ITDV/61800.0 arithmetic."""
    fb45 = blood_fraction_factor(45)
    assert math.isclose(fb45, 0.7475, abs_tol=1e-12)
    mld, mhd, mbd, bvol, d_tot = 0.15, 0.05, 0.06, 30000.0, 60.0
    expected = 0.12 * (mld * d_tot) + 0.08 * (mhd * d_tot) + fb45 * ((mbd * d_tot) * bvol / JIN_BODY_VOLUME_CC)  # noqa: E501
    ok, got, ceil = check_l2_edic_ceiling(45, d_tot, mld, mhd, mbd, bvol, edic_std=5.0)
    assert math.isclose(got, expected, abs_tol=1e-12)
    assert math.isclose(ceil, 5.0, abs_tol=1e-12)
    assert ok == (expected <= 5.0 + 1e-12)


def test_active_dose_rate_incomplete_repair_effect() -> None:
    """Protracted 60 Gy/h strictly lowers OAR NTCP vs 1,440 Gy/h FFF at short 4h gap."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coh = load_l2_cohort("3_PROSTATE", dev)
    d = torch.full((2, 10), 4.0, dtype=torch.float64, device=dev)
    t = torch.tensor([[i * 4.5 for i in range(10)], [i * 4.5 for i in range(10)]], dtype=torch.float64, device=dev)  # noqa: E501
    dr = torch.cat([torch.full((1, 10), 60.0, dtype=torch.float64, device=dev),
                    torch.full((1, 10), 1440.0, dtype=torch.float64, device=dev)], dim=0)
    m = torch.ones((2, 10), dtype=torch.bool, device=dev)
    ev = evaluate_l2_batch(d, t, dr, m, coh)
    assert float(ev.max_oar_ntcp[0].item()) < float(ev.max_oar_ntcp[1].item())


def test_g2m_anchored_batch_properties() -> None:
    """24h-anchored G2/M ODE gives exact 0 differential at 24h, peak<0.40, 8-12h > 4h/24h."""
    d = np.array([[2.5, 2.5], [2.5, 2.5], [2.5, 2.5]], dtype=np.float64)
    dr = np.full((3, 2), 60.0, dtype=np.float64)
    tau = 2.5 / 60.0
    t = np.array([[0.0, tau + 4.0], [0.0, tau + 10.0], [0.0, tau + 24.0]], dtype=np.float64)
    m = np.ones((3, 2), dtype=bool)
    tb = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    _, dk, pk, _ = eval_g2m_anchored_batch(
        d, t, dr, m, tb, alpha=0.35, beta=0.035, t_k_h=672.0, t_eff_h=72.0, b_arrest=1.8
    )
    assert abs(float(dk[2])) < 1e-12
    assert bool(np.all(pk < 0.40))
    assert float(dk[1]) > float(dk[0]) and float(dk[1]) > float(dk[2])


def test_l2_real_portpy_cohort_counts_and_sums() -> None:
    """Verify exact real PortPy.AI cohort counts (96 / 91 / 115), zero NaNs, sum(v_k)==1."""
    for cid, exp_n in (
        ("2A_NSCLC_Belderbos_RT", 96),
        ("2B_NSCLC_Huang_CRT", 91),
        ("3_PROSTATE", 115),
    ):
        coh = load_l2_cohort(cid, torch.device("cpu"))
        assert coh.n_patients == exp_n
        assert coh.body_volume_cc is not None and bool(torch.isfinite(coh.body_volume_cc).all())
        for oid in coh.s_bins:
            v_sum = coh.v_bins[oid].sum(dim=-1)
            assert bool(torch.allclose(v_sum, torch.ones_like(v_sum), atol=1e-9))


def test_mpc_edic_guard_rejects_above_ceiling() -> None:
    """Verify live EDIC guard rejects escalating schedule above max(4.0 Gy, EDIC_std)."""
    ok_bad, ed_bad, ceil_bad = check_l2_edic_ceiling(45, 78.0, 0.25, 0.15, 0.12, 61800.0, edic_std=4.5)  # noqa: E501
    assert not ok_bad and ed_bad > ceil_bad
