"""Level 2 Phase 3 CLI: exhaustive catalog, multi-seed Track A/B NSGA-III, Convex QP, Lens 3."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from scipy import optimize, stats

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS, L2Cohort, load_l2_cohort
from rfie.level2.l2_exhaustive_generator import (
    ScheduleSpec,
    build_exhaustive_catalog,
    evaluate_and_archive_catalog,
)
from rfie.level2.l2_physics_core import evaluate_l2_batch
from rfie.level2.l2_search_track_a_b import run_l2_track_nsga3
from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda


def _solve_l2_convex_qp(cohort: L2Cohort, dev: torch.device) -> dict[str, Any]:
    """Fixed-total-dose convex OAR-BED QP using exact E[s^2] & post-round primal checks."""
    n_fx, rho_t, d_std = cohort.n_std, cohort.kinetics.rho_t_gy, cohort.d_std_gy
    d_target = float(n_fx * d_std)
    d_lo, d_hi = 0.5, 8.0
    lkb_specs = [sp for sp in cohort.oar_specs if sp.model_family == "LKB"]
    # Exact E[s] and E[s^2] quadratic constraint coefficients per OAR (patient worst-case).
    oar_quads: list[tuple[float, float, float]] = []
    for sp in lkb_specs:
        s_np = cohort.s_bins[sp.organ_id].detach().cpu().numpy()
        v_np = cohort.v_bins[sp.organ_id].detach().cpu().numpy()
        s_m = float(np.max(np.sum(v_np * s_np, axis=1)))
        s2_m = float(np.max(np.sum(v_np * (s_np ** 2), axis=1)))
        rho_o = max(float(sp.rho_o_gy), 1e-6)
        bed_std_o = s_m * d_target + (s2_m / rho_o) * (n_fx * d_std * d_std)
        z_tau = float(stats.norm.ppf(min(max(float(sp.tau), 1e-6), 1.0 - 1e-6)))
        eud_tau = max(0.0, float(sp.td50_gy or 50.0) * (1.0 + float(sp.m_val or 0.1) * z_tau))
        bed_at_tau_o = eud_tau * (1.0 + 2.0 / rho_o)
        bed_cap_o = max(bed_std_o, bed_at_tau_o)
        oar_quads.append((s_m, s2_m / rho_o, bed_cap_o))

    def _obj(d: np.ndarray) -> float:
        return -float(np.sum(d) + np.sum(d * d) / max(rho_t, 1e-6))

    def _jac(d: np.ndarray) -> np.ndarray:
        return -(1.0 + 2.0 * d / max(rho_t, 1e-6))

    cons: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda d: float(np.sum(d)) - d_target, "jac": lambda d: np.ones_like(d)}  # noqa: E501
    ]
    cons.extend(
        {
            "type": "ineq",
            "fun": lambda d, a=a, b=b, c=c: c - (a * float(np.sum(d)) + b * float(np.sum(d * d))),
            "jac": lambda d, a=a, b=b: -(a + 2.0 * b * d),
        }
        for a, b, c in oar_quads
    )
    res = optimize.minimize(
        _obj, np.full(n_fx, d_std), jac=_jac, method="SLSQP",
        bounds=[(d_lo, d_hi)] * n_fx, constraints=cons, options={"maxiter": 200, "ftol": 1e-10},
    )
    d_sol = np.clip(np.asarray(res.x, dtype=np.float64), d_lo, d_hi)
    d_round = np.clip(np.round(d_sol * 4.0) / 4.0, d_lo, d_hi)
    # Enforce exact post-round primal checks strictly on d_round.
    eq_viol = abs(float(np.sum(d_round)) - d_target)
    oar_bed_viol = max(
        (max(0.0, a * float(np.sum(d_round)) + b * float(np.sum(d_round * d_round)) - c) for a, b, c in oar_quads),  # noqa: E501
        default=0.0,
    )
    prim_viol = max(eq_viol, oar_bed_viol)
    # Projected gradient residual for sum(d)=d_target on [d_lo, d_hi] at d_round.
    g = _jac(d_round)
    free = (d_round > d_lo + 1e-9) & (d_round < d_hi - 1e-9)
    lam_eq = float(np.mean(g[free])) if np.any(free) else float(np.mean(g))
    kkt_res = float(np.max(np.abs(d_round - np.clip(d_round - (g - lam_eq), d_lo, d_hi))))
    # Evaluate rounded solution with single-owner LKB.
    d_tot = torch.tensor([[float(np.sum(d_round))]], dtype=torch.float64, device=dev)
    q_eff = torch.tensor([float(np.sum(d_round * d_round))], dtype=torch.float64, device=dev)
    max_nt = 0.0
    oar_feas_round = True
    for sp in lkb_specs:
        nt, _, _ = eval_lkb_from_qeff_cuda(
            d_tot, q_eff, cohort.s_bins[sp.organ_id].unsqueeze(0),
            cohort.v_bins[sp.organ_id].unsqueeze(0),
            float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
            float(sp.n_val or 1.0), float(sp.rho_o_gy),
        )
        nt_v = float(nt.max().item())
        max_nt = max(max_nt, nt_v)
        if nt_v > float(sp.tau) + 1e-9:
            oar_feas_round = False
    return {
        "qp_success": bool(res.success),
        "d_target_gy": round(d_target, 3),
        "d_total_rounded_gy": round(float(np.sum(d_round)), 3),
        "d_total_eq_violation": round(float(eq_viol), 8),
        "post_round_oar_bed_violation": round(float(oar_bed_viol), 8),
        "post_round_primal_violation": round(float(prim_viol), 8),
        "post_round_kkt_residual": round(float(kkt_res), 8),
        "post_round_oar_feasible": bool(oar_feas_round),
        "rounded_max_oar_ntcp": round(max_nt, 6),
        "n_fx": n_fx,
    }


def _solve_l2_lens3_iso_tcp(cohort: L2Cohort, champ: dict[str, Any] | None, dev: torch.device) -> dict[str, Any]:  # noqa: E501
    """Scale champion doses (fixed gaps/dose-rate) to match S_std TCP_EoT or log10_n_surv."""
    if champ is None:
        return {"status": "NO_CHAMPION"}
    d_s = np.full(cohort.n_std, cohort.d_std_gy, dtype=np.float64)
    t_s = np.array([((i // 5) * 7 + (i % 5)) * 24.0 for i in range(cohort.n_std)], dtype=np.float64)
    dr_s = np.full(cohort.n_std, 360.0, dtype=np.float64)
    m_s = np.ones(cohort.n_std, dtype=bool)
    ode_s = simulate_tumor_ode_fused_cuda(
        torch.tensor(d_s[None, :], dtype=torch.float64, device=dev),
        torch.tensor(t_s[None, :], dtype=torch.float64, device=dev),
        torch.tensor(dr_s[None, :], dtype=torch.float64, device=dev), cohort.kinetics, mask=torch.tensor(m_s[None, :], dtype=torch.bool, device=dev),  # noqa: E501
    )
    tcp_s = float(ode_s.tcp_eot[0])
    lns_s = float(torch.log10(torch.clamp(ode_s.n_surv[0], min=1e-300)))
    mode = "tcp_eot" if tcp_s >= 1e-4 else "log10_n_surv"

    d_c = np.asarray(champ["doses"], dtype=np.float64)
    t_c = np.asarray(champ["starts_h"], dtype=np.float64)
    dr_c = np.full(d_c.size, float(champ.get("dose_rate_gy_h", 360.0)), dtype=np.float64)
    m_c = torch.ones((1, d_c.size), dtype=torch.bool, device=dev)

    def _f(lam: float) -> float:
        r = simulate_tumor_ode_fused_cuda(
            torch.tensor((d_c * lam)[None, :], dtype=torch.float64, device=dev),
            torch.tensor(t_c[None, :], dtype=torch.float64, device=dev),
            torch.tensor(dr_c[None, :], dtype=torch.float64, device=dev), cohort.kinetics, mask=m_c,
        )
        return (float(r.tcp_eot[0]) - tcp_s) if mode == "tcp_eot" else (lns_s - float(torch.log10(torch.clamp(r.n_surv[0], min=1e-300))))  # noqa: E501

    f_lo, f_hi = _f(0.25), _f(2.5)
    lam_star = float(optimize.brentq(_f, 0.25, 2.5, xtol=1e-4)) if f_lo * f_hi <= 0.0 else math.nan
    if math.isnan(lam_star):
        return {"status": "UNBRACKETED", "match_mode": mode}
    ev = evaluate_l2_batch(
        torch.tensor((d_c * lam_star)[None, :], dtype=torch.float64, device=dev),
        torch.tensor(t_c[None, :], dtype=torch.float64, device=dev),
        torch.tensor(dr_c[None, :], dtype=torch.float64, device=dev), m_c, cohort,
    )
    return {
        "status": "CONVERGED", "match_mode": mode, "lambda_star": round(lam_star, 5),
        "max_oar_ntcp_at_iso": round(float(ev.max_oar_ntcp.item()), 6),
        "immune_exposure_at_iso": round(float(ev.immune_exposure.item()), 5),
        "oar_feasible": bool(ev.feasible_oar.item()),
    }


def _pick_warm_specs(pq_path: Path, catalog: list[ScheduleSpec], max_k: int = 128) -> list[ScheduleSpec]:  # noqa: E501
    df = pd.read_parquet(pq_path)
    feas = df[df["oar_feasible"]].sort_values("p_plus_indep", ascending=False)
    ids = set(feas["schedule_id"].head(max_k).tolist())
    if not ids:
        return catalog[: min(32, len(catalog))]
    import hashlib

    def _sid(sc: ScheduleSpec) -> str:
        pay = "|".join([",".join(f"{x:.4f}" for x in sc.doses), ",".join(f"{x:.3f}" for x in sc.starts_h), ",".join(f"{x:.1f}" for x in sc.dose_rates_gy_h)])  # noqa: E501
        return hashlib.sha256(pay.encode("utf-8")).hexdigest()[:16]

    return [sc for sc in catalog if _sid(sc) in ids]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--configs", nargs="*", default=list(ALL_L2_CONFIGS))
    ap.add_argument("--pop-size", type=int, default=256)
    ap.add_argument("--n-gens", type=int, default=100)
    ap.add_argument("--max-gens", type=int, default=150)
    ap.add_argument("--n-seeds", type=int, default=3)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    vault_dir, out_dir = REPO_ROOT / "data" / "vault" / "level2", REPO_ROOT / "results" / "level2"
    out_dir.mkdir(parents=True, exist_ok=True)
    pop_sz = 16 if args.smoke else args.pop_size
    n_gens = 2 if args.smoke else args.n_gens
    max_g = 2 if args.smoke else args.max_gens
    n_seeds = 1 if args.smoke else args.n_seeds

    results: dict[str, Any] = {
        "smoke": bool(args.smoke), "device": str(dev),
        "params": {"pop_size": pop_sz, "n_gens": n_gens, "max_gens": max_g, "n_seeds": n_seeds},
        "configs": {},
    }
    for cid in args.configs:
        cohort = load_l2_cohort(cid, dev)
        cat = build_exhaustive_catalog(cid, smoke=args.smoke)
        pq_p = vault_dir / f"tier1_exhaustive_{cid}{'_smoke' if args.smoke else ''}.parquet"
        t1_sum = evaluate_and_archive_catalog(cohort, cat, pq_p)
        warm = _pick_warm_specs(pq_p, cat, max_k=max(8, pop_sz // 2))
        tr_a = run_l2_track_nsga3(cohort, track="A", pop_size=pop_sz, n_gens=n_gens, max_gens=max_g, n_seeds=n_seeds, warm_specs=warm)  # noqa: E501
        tr_b = run_l2_track_nsga3(cohort, track="B", pop_size=pop_sz, n_gens=n_gens, max_gens=max_g, n_seeds=n_seeds, warm_specs=warm)  # noqa: E501
        cvx = _solve_l2_convex_qp(cohort, dev)
        l3 = _solve_l2_lens3_iso_tcp(cohort, tr_a["champion_max_control"], dev)
        roles = {
            "track_a_oar_sparing": tr_a["champion_oar_sparing"],
            "track_a_max_control": tr_a["champion_max_control"],
            "track_a_immune_sparing": tr_a["champion_immune_sparing"],
            "track_b_g2m_champion": tr_b["champion_max_control"],
        }
        results["configs"][cid] = {
            "n_patients": cohort.n_patients, "data_source": cohort.data_source,
            "tier1_exhaustive": t1_sum, "track_a": tr_a, "track_b": tr_b,
            "candidate_roles": roles, "convex_qp": cvx, "lens3_iso_tcp": l3,
        }
        print(f"[{cid}] N={cohort.n_patients} T1={t1_sum['total_evaluated']} (feas={t1_sum['feasible_count']}) ME_A={tr_a['map_elites_cells']} ME_B={tr_b['map_elites_cells']} qp_viol={cvx['post_round_primal_violation']}", flush=True)  # noqa: E501

    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
    results["elapsed_sec"], results["peak_vram_gb"] = round(time.perf_counter() - t0, 2), round(peak_vram, 4)  # noqa: E501
    out_p = Path(out_dir / ("l2_phase3_smoke.json" if args.smoke else "l2_phase3_search_summary.json"))  # noqa: E501
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"L2 Phase 3 done in {results['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
