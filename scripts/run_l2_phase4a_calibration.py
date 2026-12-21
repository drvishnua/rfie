"""Level 2 Phase 4A: Protocol A chronological CV, Protocol C & cell-line CV, Set A/B eval."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from rfie.calibration.bayesian_models import (
    _MODELS,
    _cluster_bootstrap_stacking_cis,
    _eval_cluster_lpd,
    _run_cluster_hmc,
    optimize_stacking_weights,
)
from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS, load_l2_cohort
from rfie.level2.l2_physics_core import evaluate_l2_batch
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda

_IN_V2 = REPO_ROOT / "data" / "processed" / "level2" / "in_vitro_registry_v2.parquet"
_OUT_DIR = REPO_ROOT / "results" / "level2"


def _make_group_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:  # noqa: E501
    uniq = sorted(set(str(g) for g in groups))
    rng = np.random.default_rng(seed)
    order = np.asarray(uniq, dtype=object)
    rng.shuffle(order)
    buckets = [set(order[i::n_folds].tolist()) for i in range(n_folds)]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    g_str = np.asarray([str(g) for g in groups], dtype=object)
    for b in buckets:
        va = np.flatnonzero([g in b for g in g_str])
        tr = np.flatnonzero([g not in b for g in g_str])
        if va.size > 0 and tr.size > 0:
            folds.append((tr, va))
    return folds


def _eval_set_b_champion(
    cid: str,
    champ: dict[str, Any],
    lq_draws: np.ndarray,
    dev: torch.device,
    *,
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    cohort = load_l2_cohort(cid, dev)
    d_c = np.asarray(champ["doses"], dtype=np.float64)
    t_c = np.asarray(champ["starts_h"], dtype=np.float64)
    dr_c = np.full(d_c.size, float(champ.get("dose_rate_gy_h", 360.0)), dtype=np.float64)
    m_c = np.ones(d_c.size, dtype=bool)
    # Standard comparator
    d_std = np.full(cohort.n_std, cohort.d_std_gy, dtype=np.float64)
    t_std = np.array([((i // 5) * 7 + (i % 5)) * 24.0 for i in range(cohort.n_std)], dtype=np.float64)  # noqa: E501
    dr_std = np.full(cohort.n_std, 360.0, dtype=np.float64)
    m_std = np.ones(cohort.n_std, dtype=bool)

    rng = np.random.default_rng(seed)
    idx = np.arange(n_draws) % lq_draws.shape[0]
    a_shift = np.clip(lq_draws[idx, 0] - float(np.mean(lq_draws[:, 0])), -0.05, 0.05)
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
            torch.zeros(n_draws, dtype=torch.int64, device=dev),
            kin,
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
    surv_c = 1.0 - float(ev_c.max_oar_ntcp.item())
    surv_s = 1.0 - float(ev_s.max_oar_ntcp.item())
    dp = (tcp_c * surv_c) - (tcp_s * surv_s)
    return {
        "n_draws": n_draws,
        "p_h1a_tcp_gain": round(float(np.mean(dp > 0.0)), 6),
        "e_delta_p_plus": round(float(np.mean(dp)), 6),
        "immune_cand": round(float(ev_c.immune_exposure.item()), 5),
        "immune_std": round(float(ev_s.immune_exposure.item()), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    df = pd.read_parquet(_IN_V2)
    direct = df[df["strict_photon_confirmed"].astype(bool) & df["surviving_fraction"].notna()].copy()  # noqa: E501
    direct = direct[direct["dose_gy"].notna() & (direct["surviving_fraction"] > 0.0)].reset_index(drop=True)  # noqa: E501
    d_all = direct["dose_gy"].to_numpy(dtype=np.float64)
    y_all = -np.log(np.clip(direct["surviving_fraction"].to_numpy(dtype=np.float64), 1e-12, 1.0))
    _, c_all = np.unique(direct["experiment_identity_key"].astype(str).to_numpy(), return_inverse=True)  # noqa: E501

    # 1. Protocol A chronological split (per-paper registries only: <=2013 vs 2014-2021)
    tr_a = np.flatnonzero(direct["protocol_a_chrono_split"] == "TRAIN")
    va_a = np.flatnonzero(direct["protocol_a_chrono_split"] == "TEST")
    # 2. Protocol C experiment-clustered 5-fold CV
    folds_c = _make_group_folds(direct["experiment_identity_key"].to_numpy(), n_folds=2 if args.smoke else 5, seed=2026)  # noqa: E501
    # 3. 5-fold cell-line-grouped CV
    folds_cl = _make_group_folds(direct["cell_line_or_cohort"].to_numpy(), n_folds=2 if args.smoke else 5, seed=2027)  # noqa: E501

    n_hmc = 24 if args.smoke else 64
    n_ch = 2
    warm = 16 if args.smoke else 40
    leap = 3 if args.smoke else 4

    elpd_a: dict[str, float] = {}
    elpd_c: dict[str, float] = {}
    elpd_cl: dict[str, float] = {}
    lpd_a_cols, lpd_c_cols = [], []
    for m in _MODELS:
        da, _ = _run_cluster_hmc(m, d_all[tr_a], y_all[tr_a], c_all[tr_a], seed=4201, n_draws=n_hmc, n_chains=n_ch, warmup=warm, n_leapfrog=leap)  # noqa: E501
        la = _eval_cluster_lpd(m, da, d_all[va_a], y_all[va_a], c_all[va_a])
        elpd_a[m] = round(float(np.mean(la)), 4)
        lpd_a_cols.append(la)

        lc = np.concatenate([
            _eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=4201, n_draws=n_hmc, n_chains=n_ch, warmup=warm, n_leapfrog=leap)[0], d_all[va], y_all[va], c_all[va])  # noqa: E501
            for tr, va in folds_c
        ])
        elpd_c[m] = round(float(np.mean(lc)), 4)
        lpd_c_cols.append(lc)

        lcl = np.concatenate([
            _eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=4201, n_draws=n_hmc, n_chains=n_ch, warmup=warm, n_leapfrog=leap)[0], d_all[va], y_all[va], c_all[va])  # noqa: E501
            for tr, va in folds_cl
        ])
        elpd_cl[m] = round(float(np.mean(lcl)), 4)

    w_a = optimize_stacking_weights(np.stack(lpd_a_cols, axis=1))
    w_c = optimize_stacking_weights(np.stack(lpd_c_cols, axis=1))
    ci_c = _cluster_bootstrap_stacking_cis(np.stack(lpd_c_cols, axis=1), n_boot=100 if args.smoke else 500, seed=42)  # noqa: E501

    n_final = 32 if args.smoke else 2400
    lq_draws, lq_diag = _run_cluster_hmc(
        "LQ", d_all, y_all, c_all, seed=4202, n_draws=n_final,
        n_chains=2 if args.smoke else 4, warmup=20 if args.smoke else 240, n_leapfrog=4 if args.smoke else 10,  # noqa: E501
    )

    # Evaluate Track A/B champions if Phase 3 summary exists
    p3_name = "l2_phase3_smoke.json" if args.smoke else "l2_phase3_search_summary.json"
    p3_path = _OUT_DIR / p3_name
    set_b_eval: dict[str, Any] = {}
    if p3_path.is_file():
        p3 = json.loads(p3_path.read_text(encoding="utf-8"))
        for cid in ALL_L2_CONFIGS:
            if cid not in p3["configs"]:
                continue
            ch_a = p3["configs"][cid]["track_a"].get("champion_max_control")
            ch_b = p3["configs"][cid]["track_b"].get("champion_max_control")
            row_e: dict[str, Any] = {}
            if ch_a:
                row_e["track_a_max_control"] = _eval_set_b_champion(cid, ch_a, lq_draws, dev, n_draws=32 if args.smoke else 1000, seed=7001)  # noqa: E501
            if ch_b:
                row_e["track_b_max_control"] = _eval_set_b_champion(cid, ch_b, lq_draws, dev, n_draws=32 if args.smoke else 1000, seed=7002)  # noqa: E501
            set_b_eval[cid] = row_e

    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
    out = {
        "smoke": bool(args.smoke),
        "direct_sf_n": len(direct),
        "protocol_a_chrono_train_n": int(tr_a.size),
        "protocol_a_chrono_test_n": int(va_a.size),
        "models": list(_MODELS),
        "elpd_protocol_a_chrono": elpd_a,
        "elpd_protocol_c_experiment_cv": elpd_c,
        "elpd_cell_line_cv": elpd_cl,
        "stacking_weights_protocol_a_chrono": {m: round(float(w_a[i]), 5) for i, m in enumerate(_MODELS)},  # noqa: E501
        "stacking_weights_protocol_c": {m: round(float(w_c[i]), 5) for i, m in enumerate(_MODELS)},
        "stacking_cis_protocol_c": {m: ci_c[i] for i, m in enumerate(_MODELS)},
        "lq_final_split_rhat_max": float(lq_diag.get("split_rhat_max", lq_diag.get("rank_split_rhat_max", 0.0))),  # noqa: E501
        "lq_final_bulk_ess_min": float(lq_diag.get("ess_min", lq_diag.get("bulk_ess_min", 0.0))),
        "set_b_eval": set_b_eval,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(peak_vram, 4),
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = _OUT_DIR / ("l2_phase4a_smoke.json" if args.smoke else "l2_phase4a_calibration_summary.json")  # noqa: E501
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"L2 Phase 4A done in {out['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
