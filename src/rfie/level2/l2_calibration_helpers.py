"""Helpers for Level 2 Phase 4A full 4-model HMC stacking and Set A/B evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from rfie.level2.l2_cohorts import load_l2_cohort
from rfie.level2.l2_physics_core import evaluate_l2_batch
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda


def eval_set_b_role(
    cid: str,
    champ: dict[str, Any],
    stacked_draws_b: np.ndarray,
    dev: torch.device,
    *,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate one locked Level 2 candidate role on Set B stacked posterior draws."""
    cohort = load_l2_cohort(cid, dev)
    d_c = np.asarray(champ["doses"], dtype=np.float64)
    t_c = np.asarray(champ["starts_h"], dtype=np.float64)
    dr_c = np.full(d_c.size, float(champ.get("dose_rate_gy_h", 360.0)), dtype=np.float64)
    m_c = np.ones(d_c.size, dtype=bool)
    d_std = np.full(cohort.n_std, cohort.d_std_gy, dtype=np.float64)
    t_std = np.array([((i // 5) * 7 + (i % 5)) * 24.0 for i in range(cohort.n_std)], dtype=np.float64)  # noqa: E501
    dr_std = np.full(cohort.n_std, 360.0, dtype=np.float64)
    m_std = np.ones(cohort.n_std, dtype=bool)

    rng = np.random.default_rng(seed)
    idx = np.arange(n_draws) % stacked_draws_b.shape[0]
    a_shift = np.clip(stacked_draws_b[idx, 0] - float(np.mean(stacked_draws_b[:, 0])), -0.05, 0.05)
    kin = cohort.kinetics
    alpha_v = np.clip(kin.alpha_s + 0.25 * a_shift, 0.08, 0.65)
    rho_v = np.clip(kin.rho_t_gy * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 1.0, 15.0)
    tk_v = np.clip(kin.t_k_h * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 168.0, 1344.0)
    te_v = np.clip(kin.t_eff_h * np.exp(rng.normal(0.0, 0.08, size=n_draws)), 48.0, 720.0)
    th_v = np.clip(kin.t_half_t_h * np.exp(rng.normal(0.0, 0.40, size=n_draws)), 0.25, 3.0)
    comp = rng.dirichlet([6.5, 1.5, 2.0], size=n_draws)
    n0_v = np.clip((10.0 ** rng.uniform(5.0, 7.0, size=n_draws)) * kin.v0_cc, 1e6, 1e9)

    def _run_draws(da: np.ndarray, ta: np.ndarray, dra: np.ndarray, ma: np.ndarray) -> np.ndarray:
        res = simulate_tumor_ode_batched_params_cuda(
            torch.tensor(da[None, :], dtype=torch.float64, device=dev),
            torch.tensor(ta[None, :], dtype=torch.float64, device=dev),
            torch.tensor(dra[None, :], dtype=torch.float64, device=dev),
            torch.tensor(ma[None, :], dtype=torch.bool, device=dev),
            torch.zeros(n_draws, dtype=torch.int64, device=dev), kin,
            n0=torch.tensor(n0_v, dtype=torch.float64, device=dev),
            alpha_s=torch.tensor(alpha_v, dtype=torch.float64, device=dev),
            rho_t_gy=torch.tensor(rho_v, dtype=torch.float64, device=dev),
            t_k_h=torch.tensor(tk_v, dtype=torch.float64, device=dev),
            t_eff_h=torch.tensor(te_v, dtype=torch.float64, device=dev),
            t_half_t_h=torch.tensor(th_v, dtype=torch.float64, device=dev),
            oer_alpha=torch.full((n_draws,), kin.oer_alpha, dtype=torch.float64, device=dev),
            oer_beta=torch.full((n_draws,), kin.oer_beta, dtype=torch.float64, device=dev),
            f_s0=torch.tensor(comp[:, 0], dtype=torch.float64, device=dev),
            f_r0=torch.tensor(comp[:, 1], dtype=torch.float64, device=dev),
            f_h0=torch.tensor(comp[:, 2], dtype=torch.float64, device=dev),
        )
        return np.asarray(res.tcp_eot.reshape(-1).detach().cpu().numpy(), dtype=np.float64)

    tcp_c = _run_draws(d_c, t_c, dr_c, m_c)
    tcp_s = _run_draws(d_std, t_std, dr_std, m_std)
    ev_c = evaluate_l2_batch(
        torch.tensor(d_c[None, :], dtype=torch.float64, device=dev),
        torch.tensor(t_c[None, :], dtype=torch.float64, device=dev),
        torch.tensor(dr_c[None, :], dtype=torch.float64, device=dev),
        torch.tensor(m_c[None, :], dtype=torch.bool, device=dev), cohort,
    )
    ev_s = evaluate_l2_batch(
        torch.tensor(d_std[None, :], dtype=torch.float64, device=dev),
        torch.tensor(t_std[None, :], dtype=torch.float64, device=dev),
        torch.tensor(dr_std[None, :], dtype=torch.float64, device=dev),
        torch.tensor(m_std[None, :], dtype=torch.bool, device=dev), cohort,
    )
    oar_c, oar_s = float(ev_c.max_oar_ntcp.item()), float(ev_s.max_oar_ntcp.item())
    imm_c, imm_s = float(ev_c.immune_exposure.item()), float(ev_s.immune_exposure.item())
    dp = (tcp_c * (1.0 - oar_c)) - (tcp_s * (1.0 - oar_s))
    # Match Phase 3 exact per-organ strict non-worsening check (all organs <= S_std + 1e-6).
    strict_nw = all(
        float(ev_c.oar_ntcp_by_organ[sp.organ_id].item())
        <= float(ev_s.oar_ntcp_by_organ[sp.organ_id].item()) + 1e-6
        for sp in cohort.oar_specs
    )
    max_oar_nw = bool(oar_c <= oar_s + 1e-6)
    return {
        "n_draws": n_draws,
        "p_h1b_strict_nw": round(float(np.mean(dp > 0.0)) if strict_nw else 0.0, 6),
        "p_h1a_dominance": round(float(np.mean(dp > 0.0)), 6),
        "e_delta_p_plus": round(float(np.mean(dp)), 6),
        "e_delta_immune_exposure": round(imm_c - imm_s, 6),
        "strict_oar_le_std": strict_nw,
        "max_oar_le_std": max_oar_nw,
        "max_oar_cand": round(oar_c, 6),
        "max_oar_std": round(oar_s, 6),
        "immune_cand": round(imm_c, 5),
        "immune_std": round(imm_s, 5),
    }


def stack_all_four_models(
    models: tuple[str, ...],
    draws_a_by_m: dict[str, np.ndarray],
    draws_b_by_m: dict[str, np.ndarray],
    weights: np.ndarray,
    n_set: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    """Build exact non-overlapping Set A and Set B stacked posteriors from all 4 models."""
    rng_a = np.random.default_rng(seed + 101)
    rng_b = np.random.default_rng(seed + 202)
    counts_a: dict[str, int] = {}
    counts_b: dict[str, int] = {}
    parts_a: list[np.ndarray] = []
    parts_b: list[np.ndarray] = []
    for i, m in enumerate(models):
        n_m = round(float(weights[i]) * n_set)
        if n_m <= 0:
            counts_a[m], counts_b[m] = 0, 0
            continue
        idx_a = rng_a.integers(0, draws_a_by_m[m].shape[0], size=n_m)
        idx_b = rng_b.integers(0, draws_b_by_m[m].shape[0], size=n_m)
        parts_a.append(draws_a_by_m[m][idx_a])
        parts_b.append(draws_b_by_m[m][idx_b])
        counts_a[m], counts_b[m] = int(n_m), int(n_m)
    st_a = np.concatenate(parts_a, axis=0)
    st_b = np.concatenate(parts_b, axis=0)
    st_a = st_a[rng_a.permutation(st_a.shape[0])]
    st_b = st_b[rng_b.permutation(st_b.shape[0])]
    return st_a, st_b, counts_a, counts_b
