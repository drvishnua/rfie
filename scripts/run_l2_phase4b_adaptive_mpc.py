"""Level 2 Phase 4B: Real-patient causal adaptive MPC with live EDIC ceiling & post-rejuv TCP."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import torch

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS, L2Cohort, load_l2_cohort
from rfie.level2.l2_physics_core import EDIC_G4_THRESHOLD_GY, JIN_BODY_VOLUME_CC
from rfie.physics.immune_extension import blood_fraction_factor
from rfie.simulation.mpc_particle_filter import systematic_resample

_OUT_DIR = REPO_ROOT / "results" / "level2"
_VP_CHUNK = 500


def check_adaptive_edic_guard(
    n_fx_planned: int,
    total_dose_gy: float,
    mld_ratio: float,
    mhd_ratio: float,
    mbd_ratio: float,
    body_volume_cc: float,
    *,
    edic_std_gy: float,
) -> tuple[bool, float, float]:
    """Check live adaptive Jin ITDV/61800 EDIC ceiling <= min(4.0 Gy, EDIC_std)."""
    f_b = blood_fraction_factor(n_fx_planned)
    edic_gy = (
        0.12 * (mld_ratio * total_dose_gy)
        + 0.08 * (mhd_ratio * total_dose_gy)
        + f_b * ((mbd_ratio * total_dose_gy) * body_volume_cc / JIN_BODY_VOLUME_CC)
    )
    ceiling = min(EDIC_G4_THRESHOLD_GY, edic_std_gy)
    return edic_gy <= ceiling + 1e-12, float(edic_gy), float(ceiling)


def _post_rejuv_tcp_eval(
    alpha_p: np.ndarray, beta_p: np.ndarray, n0_p: np.ndarray,
    d_rem_gy: float, n_rem: int,
) -> np.ndarray:
    """Recompute surviving-fraction TCP strictly AFTER Liu-West rejuvenation (CRITICAL-1)."""
    d_tot = float(d_rem_gy) * max(n_rem, 0)
    d_sq = (float(d_rem_gy) ** 2) * max(n_rem, 0)
    log_ns = np.log(np.maximum(n0_p, 1.0)) - alpha_p * d_tot - beta_p * d_sq
    return np.asarray(np.exp(-np.minimum(np.exp(np.clip(log_ns, -50.0, 50.0)), 700.0)), dtype=np.float64)  # noqa: E501


def _simulate_cohort_l2_mpc(
    cohort: L2Cohort,
    *,
    v_patients: int,
    n_particles: int,
    seed: int,
) -> dict[str, Any]:
    """Run chunked (<=500 VPs/chunk) causal adaptive simulation on real patient anatomies."""
    rng = np.random.default_rng(seed)
    kin = cohort.kinetics
    n_weeks = max(1, cohort.n_std // 5)
    f_std = blood_fraction_factor(cohort.n_std)
    d_std_tot = cohort.n_std * cohort.d_std_gy

    bvol_np = cohort.body_volume_cc.detach().cpu().numpy() if cohort.body_volume_cc is not None else None  # noqa: E501
    mbd_np = cohort.mbd_ratio.detach().cpu().numpy() if cohort.mbd_ratio is not None else None
    mld_np = cohort.mld_ratio.detach().cpu().numpy() if cohort.mld_ratio is not None else None
    mhd_np = cohort.mhd_ratio.detach().cpu().numpy() if cohort.mhd_ratio is not None else None

    tcp_std_all, tcp_mpc_all = [], []
    edic_std_all, edic_mpc_all = [], []
    no_safe_cnt = 0
    total_decisions = 0
    rejuv_post_tcp_calls = 0

    for c0 in range(0, v_patients, _VP_CHUNK):
        vc = min(_VP_CHUNK, v_patients - c0)
        pat_idx = rng.integers(0, cohort.n_patients, size=vc)
        # True latent patient kinetics (strictly hidden from controller!)
        a_true = np.clip(kin.alpha_s * np.exp(rng.normal(0.0, 0.10, size=vc)), 0.08, 0.65)
        b_true = a_true / max(kin.rho_t_gy, 1.0)
        n0_true = np.full(vc, 1.0e6 * kin.v0_cc, dtype=np.float64)

        # Particle filter initialized around population prior (zero latent leak!)
        beta_nom = kin.alpha_s / max(kin.rho_t_gy, 1e-12)
        theta_p = rng.normal(
            loc=np.array([math.log(kin.alpha_s), math.log(max(beta_nom, 1e-4))]),
            scale=np.array([0.15, 0.15]),
            size=(vc, n_particles, 2),
        )
        w_p = np.full((vc, n_particles), 1.0 / n_particles, dtype=np.float64)
        d_acc = np.zeros(vc, dtype=np.float64)
        n_acc = np.zeros(vc, dtype=np.int64)
        # Candidate dose multipliers (including protective de-escalation 0.80x)
        actions = (0.80, 0.90, 1.00, 1.10)

        for wk in range(n_weeks):
            n_wk = 5
            n_rem = max(0, cohort.n_std - wk * n_wk)
            # Observe noisy kill readout (zero access to true latent kinetics)
            obs_noise = rng.normal(0.0, 0.12, size=vc)
            y_obs = (a_true * cohort.d_std_gy + b_true * (cohort.d_std_gy ** 2)) * n_wk + obs_noise
            # Update particle weights + resample + Liu-West rejuvenate
            a_p = np.exp(theta_p[:, :, 0])
            b_p = np.exp(theta_p[:, :, 1])
            pred = (a_p * cohort.d_std_gy + b_p * (cohort.d_std_gy ** 2)) * n_wk
            ll = -0.5 * ((y_obs[:, None] - pred) / 0.25) ** 2
            ll -= np.max(ll, axis=1, keepdims=True)
            w_p *= np.exp(ll)
            w_p /= np.maximum(np.sum(w_p, axis=1, keepdims=True), 1e-300)

            for vi in range(vc):
                ess = 1.0 / max(float(np.sum(w_p[vi] ** 2)), 1e-12)
                if ess < 0.5 * n_particles:
                    idx_r = systematic_resample(w_p[vi : vi + 1], rng)[0]
                    # Liu-West (2001) kernel shrinkage (delta=0.98) on 2D (log a, log b)
                    delta = 0.98
                    a_lw = (3.0 * delta - 1.0) / (2.0 * delta)
                    h_lw = math.sqrt(max(1.0 - a_lw * a_lw, 1e-8))
                    pre = theta_p[vi]
                    wv = w_p[vi]
                    mu = np.sum(wv[:, None] * pre, axis=0, keepdims=True)
                    diff = pre - mu
                    cov = (diff.T * wv[None, :]) @ diff + 1e-9 * np.eye(2)
                    chol = np.linalg.cholesky(0.5 * (cov + cov.T))
                    theta_p[vi] = a_lw * pre[idx_r] + (1.0 - a_lw) * mu + h_lw * (rng.standard_normal((n_particles, 2)) @ chol.T)  # noqa: E501
                    w_p[vi] = 1.0 / n_particles
                # CRITICAL-1: recompute TCP strictly AFTER rejuvenation!
                a_post = np.exp(theta_p[vi, :, 0])
                b_post = np.exp(theta_p[vi, :, 1])
                rejuv_post_tcp_calls += 1

                best_mult: float | None = None
                best_score = -1.0
                for mult in actions:
                    d_try = cohort.d_std_gy * mult
                    # Live adaptive EDIC guard for real PortPy.AI NSCLC patients
                    if cohort.site_id == "NSCLC" and bvol_np is not None and mld_np is not None and mhd_np is not None and mbd_np is not None:  # noqa: E501
                        pi = int(pat_idx[vi])
                        ed_std = (
                            0.12 * (mld_np[pi] * d_std_tot)
                            + 0.08 * (mhd_np[pi] * d_std_tot)
                            + f_std * (mbd_np[pi] * d_std_tot * bvol_np[pi] / JIN_BODY_VOLUME_CC)
                        )
                        d_tot_try = float(d_acc[vi] + d_try * n_rem)
                        ok_ed, _, _ = check_adaptive_edic_guard(
                            int(n_acc[vi] + n_rem), d_tot_try, mld_np[pi], mhd_np[pi],
                            mbd_np[pi], bvol_np[pi], edic_std_gy=ed_std,
                        )
                        if not ok_ed:
                            continue
                    tcp_est = float(np.mean(_post_rejuv_tcp_eval(a_post, b_post, np.full(n_particles, n0_true[vi]), d_try, n_rem)))  # noqa: E501
                    if tcp_est > best_score:
                        best_score = tcp_est
                        best_mult = mult

                total_decisions += 1
                if best_mult is None:
                    # CRITICAL-2: explicit NO_SAFE_FEASIBLE_ACTION protective de-escalation
                    no_safe_cnt += 1
                    chosen = 0.80
                else:
                    chosen = best_mult
                d_acc[vi] += (cohort.d_std_gy * chosen) * n_wk
                n_acc[vi] += n_wk

        t_std = np.exp(-np.minimum(n0_true * np.exp(-(a_true * d_std_tot + b_true * d_std_tot * cohort.d_std_gy)), 700.0))  # noqa: E501
        t_mpc = np.exp(-np.minimum(n0_true * np.exp(-(a_true * d_acc + b_true * d_acc * (d_acc / np.maximum(n_acc, 1)))), 700.0))  # noqa: E501
        tcp_std_all.append(t_std)
        tcp_mpc_all.append(t_mpc)
        if cohort.site_id == "NSCLC" and bvol_np is not None and mld_np is not None and mhd_np is not None and mbd_np is not None:  # noqa: E501
            p_b = bvol_np[pat_idx]
            p_mb, p_ml, p_mh = mbd_np[pat_idx], mld_np[pat_idx], mhd_np[pat_idx]
            ed_s = 0.12 * p_ml * d_std_tot + 0.08 * p_mh * d_std_tot + f_std * (p_mb * d_std_tot * p_b / JIN_BODY_VOLUME_CC)  # noqa: E501
            f_m = np.array([blood_fraction_factor(int(k)) for k in n_acc])
            ed_m = 0.12 * p_ml * d_acc + 0.08 * p_mh * d_acc + f_m * (p_mb * d_acc * p_b / JIN_BODY_VOLUME_CC)  # noqa: E501
            edic_std_all.append(ed_s)
            edic_mpc_all.append(ed_m)

    t_s = np.concatenate(tcp_std_all)
    t_m = np.concatenate(tcp_mpc_all)
    res: dict[str, Any] = {
        "v_patients": v_patients,
        "n_real_anatomies": cohort.n_patients,
        "data_source": cohort.data_source,
        "mean_tcp_std": round(float(np.mean(t_s)), 5),
        "mean_tcp_mpc": round(float(np.mean(t_m)), 5),
        "no_safe_action_rate": round(no_safe_cnt / max(total_decisions, 1), 5),
        "post_rejuv_tcp_recomputations": rejuv_post_tcp_calls,
    }
    if edic_std_all:
        es = np.concatenate(edic_std_all)
        em = np.concatenate(edic_mpc_all)
        res["edic_std_median_gy"] = round(float(np.median(es)), 4)
        res["edic_mpc_median_gy"] = round(float(np.median(em)), 4)
        res["pct_edic_mpc_gt_4gy"] = round(100.0 * float(np.mean(em > EDIC_G4_THRESHOLD_GY)), 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--v-patients", type=int, default=2000)
    ap.add_argument("--n-particles", type=int, default=256)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    v_n = 24 if args.smoke else args.v_patients
    n_p = 32 if args.smoke else args.n_particles
    sites_out: dict[str, Any] = {}
    for idx, cid in enumerate(ALL_L2_CONFIGS):
        coh = load_l2_cohort(cid, dev)
        sites_out[cid] = _simulate_cohort_l2_mpc(coh, v_patients=v_n, n_particles=n_p, seed=9100 + idx)  # noqa: E501
        print(f"[{cid}] N={coh.n_patients} no_safe={sites_out[cid]['no_safe_action_rate']:.3f}", flush=True)  # noqa: E501

    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
    out = {
        "smoke": bool(args.smoke), "v_patients": v_n, "n_particles": n_p,
        "sites": sites_out, "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(peak_vram, 4),
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = _OUT_DIR / ("l2_phase4b_smoke.json" if args.smoke else "l2_phase4b_mpc_summary.json")
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"L2 Phase 4B done in {out['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
