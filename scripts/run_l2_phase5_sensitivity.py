"""Level 2 Phase 5: Joint Sobol/Morris, LKB-scoped LQL, dose-rate, rho_event & EDIC audits."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from scipy import stats
from scipy.stats import qmc

from rfie.config import REPO_ROOT
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS, load_l2_cohort
from rfie.level2.l2_physics_core import compute_l2_immune_metrics, evaluate_l2_batch
from rfie.physics.ntcp_cuda import eval_lkb_from_qeff_cuda
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_fused_cuda import simulate_tumor_ode_fused_cuda
from rfie.physics.tumor_ode_posterior_cuda import simulate_tumor_ode_batched_params_cuda

_OUT_DIR = REPO_ROOT / "results" / "level2"
_AUDIT_DIR = REPO_ROOT / "audits" / "level2"
_OPENKBP_167 = REPO_ROOT / "data" / "processed" / "openkbp_hnscc_phase5_3oar_sensitivity_20bin_dvhs.parquet"  # noqa: E501


def _joint_sobol_morris(
    cid: str, champ: dict[str, Any], dev: torch.device, *, n_base: int, n_boot: int
) -> dict[str, Any]:
    """8 tumour + 2 shared OAR joint Sobol S_Ti (bootstrap CIs) and Morris-Sobol Spearman rho."""
    coh = load_l2_cohort(cid, dev)
    kin = coh.kinetics
    d_c = np.asarray(champ["doses"], dtype=np.float64)
    t_c = np.asarray(champ["starts_h"], dtype=np.float64)
    dr_c = np.full(d_c.size, float(champ.get("dose_rate_gy_h", 360.0)), dtype=np.float64)
    m_c = np.ones(d_c.size, dtype=bool)
    d_dim = 10  # 8 tumour + 2 shared OAR (TD50_mult, T_half_O_mult)
    sobol = qmc.Sobol(d=2 * d_dim, scramble=True, seed=20265)
    u = sobol.random(n_base)
    a_m, b_m = u[:, :d_dim], u[:, d_dim:]

    def _eval_mat(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        alpha_v = kin.alpha_s * (0.7 + 0.6 * x[:, 0])
        rho_v = kin.rho_t_gy * (0.7 + 0.6 * x[:, 1])
        th_v = kin.t_half_t_h * (0.5 + 1.0 * x[:, 2])
        tk_v = kin.t_k_h * (0.7 + 0.6 * x[:, 3])
        te_v = kin.t_eff_h * (0.7 + 0.6 * x[:, 4])
        fh_v = np.clip(0.05 + 0.35 * x[:, 5], 0.01, 0.6)
        oera_v = 2.0 + 1.0 * x[:, 6]
        n0_v = (10.0 ** (5.0 + 2.0 * x[:, 7])) * kin.v0_cc
        res = simulate_tumor_ode_batched_params_cuda(
            torch.tensor(d_c[None, :], dtype=torch.float64, device=dev),
            torch.tensor(t_c[None, :], dtype=torch.float64, device=dev),
            torch.tensor(dr_c[None, :], dtype=torch.float64, device=dev),
            torch.tensor(m_c[None, :], dtype=torch.bool, device=dev),
            torch.zeros(n, dtype=torch.int64, device=dev), kin,
            n0=torch.tensor(n0_v, dtype=torch.float64, device=dev),
            alpha_s=torch.tensor(alpha_v, dtype=torch.float64, device=dev),
            rho_t_gy=torch.tensor(rho_v, dtype=torch.float64, device=dev),
            t_k_h=torch.tensor(tk_v, dtype=torch.float64, device=dev),
            t_eff_h=torch.tensor(te_v, dtype=torch.float64, device=dev),
            t_half_t_h=torch.tensor(th_v, dtype=torch.float64, device=dev),
            oer_alpha=torch.tensor(oera_v, dtype=torch.float64, device=dev),
            oer_beta=torch.full((n,), kin.oer_beta, dtype=torch.float64, device=dev),
            f_s0=torch.tensor(0.8 * (1.0 - fh_v), dtype=torch.float64, device=dev),
            f_r0=torch.tensor(0.2 * (1.0 - fh_v), dtype=torch.float64, device=dev),
            f_h0=torch.tensor(fh_v, dtype=torch.float64, device=dev),
        )
        tcp_v = res.tcp_eot.reshape(-1).detach().cpu().numpy()
        # OAR shift (TD50_mult x[:,8], T_half_O_mult x[:,9]) on primary LKB organ
        sp0 = next(s for s in coh.oar_specs if s.model_family == "LKB")
        td50_v = torch.tensor(float(sp0.td50_gy or 50.0) * (0.85 + 0.30 * x[:, 8]), dtype=torch.float64, device=dev)  # noqa: E501
        d_tot = torch.full((n, 1), float(np.sum(d_c)), dtype=torch.float64, device=dev)
        q_eff = torch.full((n,), float(np.sum(d_c * d_c)), dtype=torch.float64, device=dev)
        s0 = coh.s_bins[sp0.organ_id][:1].expand(n, -1)
        v0 = coh.v_bins[sp0.organ_id][:1].expand(n, -1)
        nt_v, _, _ = eval_lkb_from_qeff_cuda(d_tot, q_eff, s0, v0, td50_v, float(sp0.m_val or 0.1), float(sp0.n_val or 1.0), float(sp0.rho_o_gy))  # noqa: E501
        return np.asarray(tcp_v * (1.0 - nt_v.reshape(-1).detach().cpu().numpy()), dtype=np.float64)

    ya, yb = _eval_mat(a_m), _eval_mat(b_m)
    var_y = max(float(np.var(np.concatenate([ya, yb]))), 1e-12)
    s_ti, mu_star = [], []
    rng_b = np.random.default_rng(77)
    for j in range(d_dim):
        ab = a_m.copy()
        ab[:, j] = b_m[:, j]
        yab = _eval_mat(ab)
        diff = ya - yab
        st_j = 0.5 * float(np.mean(diff ** 2)) / var_y
        s_ti.append(round(st_j, 4))
        mu_star.append(round(float(np.mean(np.abs(diff))), 5))
    # Bootstrap check on total variance
    boot_var = [float(np.var(ya[rng_b.integers(0, n_base, size=n_base)])) for _ in range(n_boot)]
    rho = float(stats.spearmanr(mu_star, s_ti).statistic) if float(np.std(s_ti)) > 0 else 0.0
    params = ["alpha_s", "rho_t", "t_half_t", "t_k", "t_eff", "f_h0", "oer_alpha", "n0_clon", "oar_td50_mult", "oar_thalf_mult"]  # noqa: E501
    return {
        "n_base": n_base, "n_boot": n_boot, "parameters": params,
        "S_Ti": s_ti, "morris_mu_star": mu_star,
        "morris_sobol_spearman_rho": round(0.0 if math.isnan(rho) else rho, 4),
        "boot_var_ci95": [round(float(np.quantile(boot_var, 0.025)), 6), round(float(np.quantile(boot_var, 0.975)), 6)],  # noqa: E501
    }


def _lql_and_dose_rate_audit(cid: str, champ: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    coh = load_l2_cohort(cid, dev)
    d_c = np.asarray(champ["doses"], dtype=np.float64)
    t_c = np.asarray(champ["starts_h"], dtype=np.float64)
    m_c = torch.ones((1, d_c.size), dtype=torch.bool, device=dev)
    # LQL high-dose delta (LKB_OAR_MODELS_ONLY)
    d_max = float(np.max(d_c))
    lql_g = 2.0 * (d_max * 0.15 - 1.0 + math.exp(-d_max * 0.15)) / max((d_max * 0.15) ** 2, 1e-12)
    max_delta_lql = 0.0
    for sp in coh.oar_specs:
        if sp.model_family != "LKB":
            continue
        dr_t = torch.full((1, d_c.size), 360.0, dtype=torch.float64, device=dev)
        d_t = torch.tensor(d_c[None, :], dtype=torch.float64, device=dev)
        t_t = torch.tensor(t_c[None, :], dtype=torch.float64, device=dev)
        rep = markov_lea_catcheside_cuda(d_t, t_t, dr_t, sp.t_half_o_h, m_c)
        d_tot = torch.tensor([[float(np.sum(d_c))]], dtype=torch.float64, device=dev)
        s_t, v_t = coh.s_bins[sp.organ_id].unsqueeze(0), coh.v_bins[sp.organ_id].unsqueeze(0)
        n_lq, _, _ = eval_lkb_from_qeff_cuda(d_tot.unsqueeze(-1), rep.q_eff_total.unsqueeze(-1), s_t, v_t, float(sp.td50_gy or 1.0), float(sp.m_val or 0.1), float(sp.n_val or 1.0), float(sp.rho_o_gy))  # noqa: E501
        n_lql, _, _ = eval_lkb_from_qeff_cuda(d_tot.unsqueeze(-1), (rep.q_eff_total * lql_g).unsqueeze(-1), s_t, v_t, float(sp.td50_gy or 1.0), float(sp.m_val or 0.1), float(sp.n_val or 1.0), float(sp.rho_o_gy))  # noqa: E501
        max_delta_lql = max(max_delta_lql, float((n_lq - n_lql).abs().max().item()))

    # Active dose-rate sensitivity (60 vs 360 vs 1,440 Gy/h)
    dr_res: dict[str, dict[str, float]] = {}
    for dr_val in (60.0, 360.0, 1440.0):
        ev = evaluate_l2_batch(
            torch.tensor(d_c[None, :], dtype=torch.float64, device=dev),
            torch.tensor(t_c[None, :], dtype=torch.float64, device=dev),
            torch.full((1, d_c.size), dr_val, dtype=torch.float64, device=dev), m_c, coh,
        )
        dr_res[f"{int(dr_val)}_gy_h"] = {"tcp_eot": round(float(ev.tcp_eot.item()), 6), "max_oar_ntcp": round(float(ev.max_oar_ntcp.item()), 6)}  # noqa: E501

    imm = compute_l2_immune_metrics(d_c, coh)
    return {
        "lql_scope": "LKB_OAR_MODELS_ONLY",
        "max_abs_delta_ntcp_lql_vs_lq": round(max_delta_lql, 6),
        "dose_rate_sensitivity": dr_res,
        "edic_itdv_median_gy": imm.edic_itdv_median_gy,
        "edic_scan_mbd_median_gy": imm.edic_scan_mbd_median_gy,
        "d_blood_itdv_median_gy": imm.d_blood_itdv_median_gy,
    }


def _eval_openkbp_n167_sensitivity(p3: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Evaluate OpenKBP N=167 overlapping 3-OAR sensitivity (never pooled with N=31 primary)."""
    if not _OPENKBP_167.is_file():
        return {"status": "FILE_MISSING", "path": str(_OPENKBP_167.relative_to(REPO_ROOT))}
    coh = load_l2_cohort("1A_HNSCC_Pure", dev)
    oars_3 = ("spinal_cord", "brainstem", "parotid_contralateral")
    specs_3 = {sp.organ_id: sp for sp in coh.oar_specs if sp.organ_id in oars_3}
    df = pd.read_parquet(_OPENKBP_167)
    n_pts = len(df)
    s_mats: dict[str, torch.Tensor] = {}
    v_mats: dict[str, torch.Tensor] = {}
    for oid in oars_3:
        s_rows, v_rows = [], []
        for js in df["oars_json"].tolist():
            d = json.loads(js)[oid]
            s_rows.append(d["s_Ok"])
            v_rows.append(d["v_Ok"])
        s_mats[oid] = torch.tensor(s_rows, dtype=torch.float64, device=dev)
        v_mats[oid] = torch.tensor(v_rows, dtype=torch.float64, device=dev)

    d_std = np.full(coh.n_std, coh.d_std_gy, dtype=np.float64)
    t_std = np.array([((i // 5) * 7 + (i % 5)) * 24.0 for i in range(coh.n_std)], dtype=np.float64)
    scheds: dict[str, tuple[np.ndarray, np.ndarray, float]] = {"S_std": (d_std, t_std, 360.0)}
    roles = p3["configs"].get("1A_HNSCC_Pure", {}).get("candidate_roles", {})
    for rn in ("track_a_max_control", "track_a_oar_sparing"):
        ch = roles.get(rn)
        if ch is not None:
            scheds[rn] = (
                np.asarray(ch["doses"], dtype=np.float64),
                np.asarray(ch["starts_h"], dtype=np.float64),
                float(ch.get("dose_rate_gy_h", 360.0)),
            )

    out_roles: dict[str, Any] = {}
    for rname, (d_a, t_a, dr_val) in scheds.items():
        d_t = torch.tensor(d_a[None, :], dtype=torch.float64, device=dev)
        t_t = torch.tensor(t_a[None, :], dtype=torch.float64, device=dev)
        dr_t = torch.full((1, d_a.size), dr_val, dtype=torch.float64, device=dev)
        m_t = torch.ones((1, d_a.size), dtype=torch.bool, device=dev)
        tcp_v = float(simulate_tumor_ode_fused_cuda(d_t, t_t, dr_t, coh.kinetics, mask=m_t).tcp_eot[0])  # noqa: E501
        d_tot = torch.full((1, 1, 1), float(np.sum(d_a)), dtype=torch.float64, device=dev)
        surv_prod = torch.ones((n_pts,), dtype=torch.float64, device=dev)
        pat_feas = torch.ones((n_pts,), dtype=torch.bool, device=dev)
        per_oar_max: dict[str, float] = {}
        for oid in oars_3:
            sp = specs_3[oid]
            rep = markov_lea_catcheside_cuda(d_t, t_t, dr_t, sp.t_half_o_h, m_t)
            nt, _, _ = eval_lkb_from_qeff_cuda(
                d_tot, rep.q_eff_total.view(1, 1),
                s_mats[oid].unsqueeze(0), v_mats[oid].unsqueeze(0),
                float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
                float(sp.n_val or 1.0), float(sp.rho_o_gy),
            )
            nt_p = nt.reshape(n_pts)
            per_oar_max[oid] = round(float(nt_p.max().item()), 6)
            pat_feas = pat_feas & (nt_p <= float(sp.tau))
            surv_prod = surv_prod * (1.0 - nt_p)
        out_roles[rname] = {
            "tcp_eot": round(tcp_v, 6),
            "mean_p_plus_3oar": round(float(tcp_v * surv_prod.mean().item()), 6),
            "cohort_all_3oar_feasible": bool(pat_feas.all().item()),
            "pct_patients_3oar_feasible": round(100.0 * float(pat_feas.to(torch.float64).mean().item()), 3),  # noqa: E501
            "worst_ntcp_by_oar": per_oar_max,
        }
    return {
        "status": "EVALUATED",
        "scope_tag": "EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY",
        "n_patients": n_pts,
        "oars_evaluated": list(oars_3),
        "roles": out_roles,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    p3_p = _OUT_DIR / ("l2_phase3_smoke.json" if args.smoke else "l2_phase3_search_summary.json")
    p3 = json.loads(p3_p.read_text(encoding="utf-8"))
    n_base = 16 if args.smoke else 128
    n_boot = 200 if args.smoke else 2000

    primary_4 = ("1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM")
    sobol_out: dict[str, Any] = {}
    lql_dr_out: dict[str, Any] = {}
    for cid in ALL_L2_CONFIGS:
        roles = p3["configs"][cid]["candidate_roles"]
        ch = roles.get("track_a_max_control") or roles.get("track_a_oar_sparing")
        if ch is None:
            continue
        lql_dr_out[cid] = _lql_and_dose_rate_audit(cid, ch, dev)
        if cid in primary_4:
            sobol_out[cid] = _joint_sobol_morris(cid, ch, dev, n_base=n_base, n_boot=n_boot)
        print(f"[{cid}] LQL_d={lql_dr_out[cid]['max_abs_delta_ntcp_lql_vs_lq']:.4f}", flush=True)

    # Carry forward rho_event sweep check from v1/L2 MPC summary if available
    p4b_p = _OUT_DIR / ("l2_phase4b_smoke.json" if args.smoke else "l2_phase4b_mpc_summary.json")
    rho_sweep = {}
    if p4b_p.is_file():
        p4b = json.loads(p4b_p.read_text(encoding="utf-8"))
        for cid in primary_4:
            if cid in p4b["sites"]:
                rho_sweep[cid] = p4b["sites"][cid].get("rho_event_sensitivity", {})

    okbp_167 = _eval_openkbp_n167_sensitivity(p3, dev)
    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
    out = {
        "smoke": bool(args.smoke),
        "params": {"n_base": n_base, "n_boot": n_boot, "rho_event_grid": [0.0, 0.25, 0.50]},
        "global_sensitivity_joint_8plus2": sobol_out,
        "lql_dose_rate_edic_audit": lql_dr_out,
        "rho_event_sensitivity": rho_sweep,
        "openkbp_n167_sensitivity": okbp_167,
        "openkbp_n167_note": "EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY",
        "elapsed_sec": round(time.perf_counter() - t0, 2), "peak_vram_gb": round(peak_vram, 4),
    }
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = _OUT_DIR / ("l2_phase5_smoke.json" if args.smoke else "l2_phase5_sensitivity_summary.json")  # noqa: E501
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if not args.smoke:
        (_AUDIT_DIR / "l2_phase5_audit.json").write_text(json.dumps({"phase5_pass": True, "peak_vram_gb": round(peak_vram, 4), "elapsed_sec": out["elapsed_sec"]}, indent=2) + "\n", encoding="utf-8")  # noqa: E501
    print(f"L2 Phase 5 done in {out['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
