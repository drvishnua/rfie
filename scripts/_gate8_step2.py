"""Phase 2 Step 2 Gate 8 verification helpers (50k ODE throughput, 6-config, W_95/5, H2b)."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import Tensor

from rfie.physics import (
    BatchedSiteKinetics,
    evaluate_config_cuda,
    load_site_kinetics_dict,
    make_mon_fri_schedule_tensors,
    simulate_tumor_ode_cuda,
    solve_h2b_projection_cuda,
    solve_w95_5_window_cuda,
    verify_h2b_distinct_singularity_cuda,
)


def run_step2_gate8_checks(
    dev: torch.device,
    d_c: Tensor,
    t_c: Tensor,
    dr_c: Tensor,
    m_c: Tensor,
    d64: Tensor,
    t64: Tensor,
    dr64: Tensor,
    d32: Tensor,
    t32: Tensor,
    dr32: Tensor,
    m64: Tensor,
) -> tuple[dict[str, Any], bool]:
    """Run B=50,000 CUDA ODE throughput, 6-config, W_95/5, H2b, and batched-kinetics parity."""
    kin_h = load_site_kinetics_dict()["HNSCC"]

    # 1. B=50,000 CUDA ODE throughput benchmark.
    d50_64, t50_64, dr50_64 = d64.repeat(5, 1), t64.repeat(5, 1), dr64.repeat(5, 1)
    d50_32, t50_32, dr50_32 = d32.repeat(5, 1), t32.repeat(5, 1), dr32.repeat(5, 1)
    m50 = m64.repeat(5, 1)
    _ = simulate_tumor_ode_cuda(d50_64[:64], t50_64[:64], dr50_64[:64], kin_h, mask=m50[:64])
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    o50_64 = simulate_tumor_ode_cuda(d50_64, t50_64, dr50_64, kin_h, mask=m50)
    torch.cuda.synchronize(dev)
    dt50_64 = time.perf_counter() - t0

    _ = simulate_tumor_ode_cuda(d50_32[:64], t50_32[:64], dr50_32[:64], kin_h, mask=m50[:64])
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    o50_32 = simulate_tumor_ode_cuda(d50_32, t50_32, dr50_32, kin_h, mask=m50)
    torch.cuda.synchronize(dev)
    dt50_32 = time.perf_counter() - t1
    assert bool(torch.all(torch.isfinite(o50_64.tcp_eot)))
    assert bool(torch.all(torch.isfinite(o50_32.tcp_eot)))

    # 2. Six-config CUDA vs CPU parity on B=256 subset.
    obj_parity: dict[str, dict[str, float]] = {}
    for cid in (
        "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
        "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
    ):
        smoke = cid.startswith("1")
        rc = evaluate_config_cuda(
            cid, d_c[:256], t_c[:256], dr_c[:256],
            mask=m_c[:256], allow_synthetic_hnscc_smoke=smoke,
        )
        rg = evaluate_config_cuda(
            cid, d64[:256], t64[:256], dr64[:256],
            mask=m64[:256], allow_synthetic_hnscc_smoke=smoke,
        )
        p_diff = float(torch.abs(rg.p_plus_indep.cpu() - rc.p_plus_indep).max().item())
        t_diff = float(torch.abs(rg.tcp_eot.cpu() - rc.tcp_eot).max().item())
        obj_parity[cid] = {"p_plus_max_abs_diff": p_diff, "tcp_max_abs_diff": t_diff}

    d30, g30, dr30 = make_mon_fri_schedule_tensors(30, device=dev)
    t30 = torch.zeros_like(d30)
    t30[1:] = torch.cumsum(d30[:-1] / dr30[:-1] + g30, dim=0)
    res_low = evaluate_config_cuda(
        "2B_NSCLC_Huang_CRT", d30, t30, dr30, stratum="Low_Sparing"
    )

    # 3. W_95/5 across 4 Tier B Moderate_Sparing configs on CUDA.
    w95_5: dict[str, Any] = {}
    for cid, nfx in (
        ("3_PROSTATE", 39), ("2A_NSCLC_Belderbos_RT", 30),
        ("4_GBM", 30), ("2B_NSCLC_Huang_CRT", 30),
    ):
        drf, gf, drr = make_mon_fri_schedule_tensors(nfx, device=dev)
        wr = solve_w95_5_window_cuda(cid, drf, gf, drr, stratum="Moderate_Sparing")
        w95_5[cid] = {
            "attainable": wr.attainable, "status": wr.status,
            "zero_dose_ntcp": round(wr.zero_dose_ntcp, 6),
            "w95_5_ratio": round(wr.w95_5_ratio, 4) if wr.w95_5_ratio is not None else None,
        }

    # 4. H2b 3x3 front_loaded dt=4h + singularity check.
    w_front = torch.tensor([1.9, 1.7, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1], dtype=torch.float64)
    d_h2b = torch.full((10,), 2.0, dtype=torch.float64)
    t_h2b = torch.arange(10, dtype=torch.float64) * 4.0
    dr_h2b = torch.full((10,), 360.0, dtype=torch.float64)
    h2b_cell = solve_h2b_projection_cuda(
        w_front, d_h2b, t_h2b, dr_h2b, t_half_t_h=1.0, t_half_o_h=3.5
    )
    sing = verify_h2b_distinct_singularity_cuda()

    # 5. Batched [B] kinetics parity (B=256) on CUDA f64 & f32 vs CPU f64.
    b_sub = 256
    alphas = torch.linspace(kin_h.alpha_s * 0.85, kin_h.alpha_s * 1.15, b_sub, dtype=torch.float64)
    rhos = torch.linspace(8.0, 12.0, b_sub, dtype=torch.float64)
    bk_c = BatchedSiteKinetics(base=kin_h, alpha_s=alphas, rho_t_gy=rhos)
    bk_g64 = BatchedSiteKinetics(base=kin_h, alpha_s=alphas.to(dev), rho_t_gy=rhos.to(dev))
    bk_g32 = BatchedSiteKinetics(
        base=kin_h, alpha_s=alphas.to(dev, torch.float32), rho_t_gy=rhos.to(dev, torch.float32)
    )
    bc_res = simulate_tumor_ode_cuda(d_c[:b_sub], t_c[:b_sub], dr_c[:b_sub], bk_c, mask=m_c[:b_sub])
    bg64 = simulate_tumor_ode_cuda(d64[:b_sub], t64[:b_sub], dr64[:b_sub], bk_g64, mask=m64[:b_sub])
    bg32 = simulate_tumor_ode_cuda(d32[:b_sub], t32[:b_sub], dr32[:b_sub], bk_g32, mask=m64[:b_sub])
    bk_f64_err = float(torch.abs(bg64.tcp_eot.cpu() - bc_res.tcp_eot).max().item())
    bk_f32_t = bg32.tcp_eot.cpu().to(torch.float64)
    bk_f32_err = float(torch.abs(bk_f32_t - bc_res.tcp_eot).max().item())

    step2_ok = (
        all(
            v["p_plus_max_abs_diff"] < 1e-11 and v["tcp_max_abs_diff"] < 1e-11
            for v in obj_parity.values()
        )
        and res_low.cohort_status == "NO_FEASIBLE_CANDIDATE_FOUND"
        and w95_5["3_PROSTATE"]["attainable"] and w95_5["2A_NSCLC_Belderbos_RT"]["attainable"]
        and w95_5["4_GBM"]["attainable"] and (not w95_5["2B_NSCLC_Huang_CRT"]["attainable"])
        and h2b_cell.bed_residual_gy <= 1e-10
        and sing.flag == "SINGULAR_DENOMINATOR_NO_CROSSOVER"
        and bk_f64_err < 1e-11 and bk_f32_err < 1e-5
    )
    payload: dict[str, Any] = {
        "ode_50k_hnscc_cuda_f64_sec": round(dt50_64, 3),
        "ode_50k_hnscc_cuda_f32_sec": round(dt50_32, 3),
        "ode_50k_cuda_f64_throughput_sched_per_sec": round(50_000 / max(1e-6, dt50_64), 1),
        "ode_50k_cuda_f32_throughput_sched_per_sec": round(50_000 / max(1e-6, dt50_32), 1),
        "objectives_6_configs_parity": obj_parity,
        "huang_low_sparing_cohort_status": res_low.cohort_status,
        "w95_5_tier_b_moderate": w95_5,
        "h2b_front_loaded_dt4h": {
            "lambda_star": round(h2b_cell.lambda_star, 6),
            "bed_residual_gy": h2b_cell.bed_residual_gy,
            "flag": h2b_cell.flag,
        },
        "h2b_singularity_check": {
            "l2_distance_gy": round(sing.l2_distance_gy, 4),
            "delta_q_t_eff_gy2": sing.delta_q_t_eff_gy2,
            "delta_q_tilde_o_eff_gy2": round(sing.delta_q_tilde_o_eff_gy2, 4),
            "flag": sing.flag,
        },
        "batched_kinetics_parity_b256": {
            "cuda_f64_vs_cpu_f64_max_abs": bk_f64_err,
            "cuda_f32_vs_cpu_f64_max_abs": bk_f32_err,
        },
        "step2_pass": step2_ok,
    }
    return payload, step2_ok
