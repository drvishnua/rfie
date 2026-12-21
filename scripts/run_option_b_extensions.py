"""Run Option B (OSF_Deviation_003): 10-family taxonomy, 4th-R G2/M sync, & 6th-R immune audit."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rfie.calibration.posterior_eval_cuda import _get_hnscc_n31_n47_indices
from rfie.config import MANIFEST_DIR, REPO_ROOT
from rfie.physics.cell_cycle_extension import (
    CELL_CYCLE_TAG,
    compute_brenner_resensitization,
    simulate_cell_cycle_sync,
)
from rfie.physics.immune_extension import (
    EDIC_TAG,
    G4_LYMPHOPENIA_THRESHOLD_GY,
    blood_fraction_factor,
    evaluate_immune_audit,
)
from rfie.physics.ntcp_cuda import load_ntcp_registry_specs, load_tier_b_dvhs
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP, evaluate_config_cuda
from rfie.physics.option_b_schedules import _std_params, build_10_family_taxonomy
from rfie.physics.repair_cuda import markov_lea_catcheside_cuda
from rfie.physics.tumor_ode_cuda import load_site_kinetics_dict
from rfie.search.arm0_and_lens2 import load_openkbp_hnscc_cohort

_ALL_6: tuple[str, ...] = (
    "1A_HNSCC_Pure",
    "1B_HNSCC_Hybrid",
    "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT",
    "3_PROSTATE",
    "4_GBM",
)
_OUT_DIR = REPO_ROOT / "results" / "option_b"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()  # noqa: E501
    except Exception:
        return "UNKNOWN"


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _exact_binding_eqd2(
    d_t: torch.Tensor,
    t_t: torch.Tensor,
    dr_t: torch.Tensor,
    m_t: torch.Tensor,
    site: str,
    oid: str,
    specs: dict[tuple[str, str], Any],
    s_o: torch.Tensor,
    v_o: torch.Tensor,
) -> float | None:
    sp = specs[(site, oid)]
    if sp.model_family != "LKB":
        return None
    d_tot = float(torch.sum(d_t).item())
    q_eff = float(markov_lea_catcheside_cuda(d_t, t_t, dr_t, sp.t_half_o_h, m_t, _validated=True).q_eff_total.item())  # noqa: E501
    s_np = s_o.cpu().numpy()
    v_np = v_o.cpu().numpy()
    if s_np.ndim == 2:
        eqd2_bins = (s_np * d_tot + (s_np ** 2) * q_eff / sp.rho_o_gy) / (1.0 + 2.0 / sp.rho_o_gy)
        if sp.tau <= 0.01:
            return round(float(np.mean(np.max(eqd2_bins, axis=1))), 3)
        return round(float(np.mean(np.sum(v_np * eqd2_bins, axis=1))), 3)
    eqd2_bins = (s_np * d_tot + (s_np ** 2) * q_eff / sp.rho_o_gy) / (1.0 + 2.0 / sp.rho_o_gy)
    if sp.tau <= 0.01:
        return round(float(np.max(eqd2_bins)), 3)
    return round(float(np.sum(v_np * eqd2_bins)), 3)


def main() -> int:
    t0 = time.perf_counter()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    kin_map = load_site_kinetics_dict()

    coh = load_openkbp_hnscc_cohort(REPO_ROOT / "data" / "processed" / "openkbp_hnscc_20bin_dvhs.parquet", device=dev)  # noqa: E501
    idx31, _ = _get_hnscc_n31_n47_indices(coh, specs, dev)
    dvhs_31 = {o: (coh.s_by_oar[o][idx31], coh.v_by_oar[o][idx31]) for o in coh.s_by_oar}
    tb_mod = load_tier_b_dvhs("Moderate_Sparing")
    mean_s_lung = float(sum(v * s for v, s in zip(tb_mod["NSCLC_normal_lungs"]["v_Ok"], tb_mod["NSCLC_normal_lungs"]["s_Ok"], strict=True)))  # noqa: E501
    mean_s_peri = float(sum(v * s for v, s in zip(tb_mod["NSCLC_pericardium"]["v_Ok"], tb_mod["NSCLC_pericardium"]["s_Ok"], strict=True)))  # noqa: E501

    tax_rows: list[dict[str, Any]] = []
    g2m_rows: list[dict[str, Any]] = []

    for cid in _ALL_6:
        site = CONFIG_SITE_MAP[cid]
        kin = kin_map[site]
        alpha = float(kin.alpha_s)
        beta = alpha / max(float(kin.rho_t_gy), 1e-6)
        n_std, d_std, _, _ = _std_params(cid)
        d_std_tot = n_std * d_std
        scheds = build_10_family_taxonomy(cid)
        is_nsclc = "NSCLC" in cid
        dvhs_use = dvhs_31 if "HNSCC" in cid else None

        for sc in scheds:
            d_np = np.asarray(sc.doses, dtype=np.float64)
            t_np = np.asarray(sc.t_start_h, dtype=np.float64)
            dr_np = np.asarray(sc.dose_rates, dtype=np.float64)
            d_t = torch.tensor([sc.doses], dtype=torch.float64, device=dev)
            t_t = torch.tensor([sc.t_start_h], dtype=torch.float64, device=dev)
            dr_t = torch.tensor([sc.dose_rates], dtype=torch.float64, device=dev)
            m_t = torch.ones_like(d_t, dtype=torch.bool)

            res = evaluate_config_cuda(
                cid, d_t, t_t, dr_t, mask=m_t, custom_dvhs=dvhs_use,
                allow_synthetic_hnscc_smoke=True, build_reason_strings=False,
            )
            oar_means = {o: float(v.mean().item()) for o, v in res.ntcp_by_organ.items()}
            bind_oar = max(oar_means, key=lambda o: oar_means[o])
            max_ntcp = oar_means[bind_oar]
            oar_feas = all(float(v.max().item()) <= specs[(site, o)].tau + 1e-12 for o, v in res.ntcp_by_organ.items())  # noqa: E501
            tcp_b = float(res.tcp_eot[0])
            pp_b = float(res.p_plus_indep.mean().item())
            ott_d = (float(t_np[-1]) - float(t_np[0])) / 24.0 + float(d_np[-1]) / max(float(dr_np[-1]), 1e-6) / 24.0  # noqa: E501
            t_bed = float(np.sum(d_np + (d_np ** 2) / max(float(kin.rho_t_gy), 1e-6)))

            # Binding OAR DVH tensor for exact per-bin EQD2.
            if dvhs_use and bind_oar in dvhs_use:
                s_b, v_b = dvhs_use[bind_oar]
            else:
                tb_k = {
                    "swallowing_spcm_sgl": "HNSCC_HYBRID_swallowing_spcm",
                    "normal_lungs": "NSCLC_normal_lungs",
                    "esophagus_acute_rt_alone_belderbos2005": "NSCLC_esophagus_acute",
                    "esophagus_acute_crt_huang2012": "NSCLC_esophagus_acute",
                    "spinal_cord": "NSCLC_spinal_cord",
                    "pericardium": "NSCLC_pericardium",
                    "rectum": "PROSTATE_rectum",
                    "urinary_bladder": "PROSTATE_urinary_bladder",
                    "femoral_head_worst": "PROSTATE_femoral_head_worst",
                    "brainstem": "GBM_brainstem",
                    "optic_pathway": "GBM_optic_pathway",
                    "normal_brain": "GBM_normal_brain",
                }[bind_oar]
                s_b = torch.tensor(tb_mod[tb_k]["s_Ok"], dtype=torch.float64, device=dev)
                v_b = torch.tensor(tb_mod[tb_k]["v_Ok"], dtype=torch.float64, device=dev)
            bind_eqd2 = _exact_binding_eqd2(d_t, t_t, dr_t, m_t, site, bind_oar, specs, s_b, v_b)

            br = compute_brenner_resensitization(
                d_np, t_np, dr_np, alpha=alpha, beta=beta, t_resens_h=12.0,
                sigma_alpha_rel=0.25, t_k_h=float(kin.t_k_h), t_eff_h=float(kin.t_eff_h),
                baseline_tcp_eot=tcp_b,
            )
            cc = simulate_cell_cycle_sync(
                d_np, t_np, dr_np, alpha=alpha, beta=beta,
                t_cycle_h=24.0, b_arrest=1.8, tau_block_h=8.0,
                t_k_h=float(kin.t_k_h), t_eff_h=float(kin.t_eff_h),
                baseline_tcp_eot=tcp_b,
            )
            im = evaluate_immune_audit(
                d_np, n_std=n_std, d_std_gy=d_std_tot,
                mean_s_lung=mean_s_lung if is_nsclc else None,
                mean_s_pericardium=mean_s_peri if is_nsclc else None,
            )
            fail_rsn = "" if oar_feas else f"OAR_CAP_EXCEEDED:{bind_oar}"
            row = {
                "config": cid, "family": sc.family, "schedule_name": sc.schedule_name,
                "pattern_desc": sc.pattern_desc, "n_fx": len(sc.doses),
                "total_dose_gy": round(float(np.sum(d_np)), 3), "ott_days": round(ott_d, 2),
                "tumor_bed_gy": round(t_bed, 2), "binding_oar": bind_oar,
                "binding_oar_eqd2_gy": bind_eqd2 if bind_eqd2 is not None else "",
                "max_oar_ntcp": round(max_ntcp, 6), "oar_feasible": oar_feas,
                "failure_reason": fail_rsn, "tcp_eot_baseline": round(tcp_b, 6),
                "p_plus_indep_baseline": round(pp_b, 6),
                "tcp_eot_brenner_redistr": round(br.tcp_eot_brenner, 6),
                "tcp_eot_g2m_sync": round(cc.tcp_eot_sync, 6),
                "delta_tcp_g2m_vs_base": round(cc.tcp_eot_sync - tcp_b, 6),
                "f_blood_n": round(im.f_blood_n, 5), "r_blood_vs_std": round(im.r_blood_vs_std, 5),
                "edic_nsclc_mid_gy": round(im.edic_mid_gy, 4) if im.edic_mid_gy is not None else "",
                "edic_nsclc_low_gy": round(im.edic_low_gy, 4) if im.edic_low_gy is not None else "",
                "edic_nsclc_high_gy": round(im.edic_high_gy, 4) if im.edic_high_gy is not None else "",  # noqa: E501
                "immunogenic_window": im.immunogenic_window,
                "n_fx_6_10gy": im.n_fx_immunogenic_6_10gy,
                "n_fx_gt_12gy": im.n_fx_above_trex1_12gy,
            }
            tax_rows.append(row)
            if sc.family == "Family 8 - Priming+Boost G2M" and cid in (
                "1A_HNSCC_Pure", "2A_NSCLC_Belderbos_RT", "3_PROSTATE", "4_GBM"
            ):
                gap_lbl = sc.schedule_name.replace("PrimeBoost_gap", "").replace("h", "")
                cc_cons = simulate_cell_cycle_sync(
                    d_np, t_np, dr_np, alpha=alpha, beta=beta,
                    t_cycle_h=24.0, b_arrest=0.8, tau_block_h=8.0,
                    t_k_h=float(kin.t_k_h), t_eff_h=float(kin.t_eff_h),
                    baseline_tcp_eot=tcp_b,
                )
                cc_mod = simulate_cell_cycle_sync(
                    d_np, t_np, dr_np, alpha=alpha, beta=beta,
                    t_cycle_h=24.0, b_arrest=1.8, tau_block_h=8.0,
                    t_k_h=float(kin.t_k_h), t_eff_h=float(kin.t_eff_h),
                    baseline_tcp_eot=tcp_b,
                )
                cc_idea = simulate_cell_cycle_sync(
                    d_np, t_np, dr_np, alpha=alpha, beta=beta,
                    t_cycle_h=24.0, b_arrest=3.5, tau_block_h=8.0,
                    t_k_h=float(kin.t_k_h), t_eff_h=float(kin.t_eff_h),
                    baseline_tcp_eot=tcp_b,
                )
                g2m_rows.append({
                    "config": cid, "gap_h": int(gap_lbl), "n_fx": len(sc.doses),
                    "total_dose_gy": row["total_dose_gy"],
                    "tcp_eot_baseline": row["tcp_eot_baseline"],
                    "tcp_eot_brenner_redistr": row["tcp_eot_brenner_redistr"],
                    "delta_log_kill_cons_b08": round(cc_cons.delta_log_kill_vs_24h, 5),
                    "tcp_eot_cons_b08": round(cc_cons.tcp_eot_sync, 6),
                    "delta_tcp_cons_b08": round(cc_cons.tcp_eot_sync - tcp_b, 6),
                    "peak_g2m_cons_b08": round(cc_cons.peak_g2m_fraction, 4),
                    "delta_log_kill_mod_b18": round(cc_mod.delta_log_kill_vs_24h, 5),
                    "tcp_eot_mod_b18": round(cc_mod.tcp_eot_sync, 6),
                    "delta_tcp_mod_b18": round(cc_mod.tcp_eot_sync - tcp_b, 6),
                    "peak_g2m_mod_b18": round(cc_mod.peak_g2m_fraction, 4),
                    "delta_log_kill_ideal_b35": round(cc_idea.delta_log_kill_vs_24h, 5),
                    "tcp_eot_ideal_b35": round(cc_idea.tcp_eot_sync, 6),
                    "delta_tcp_ideal_b35": round(cc_idea.tcp_eot_sync - tcp_b, 6),
                    "peak_g2m_ideal_b35": round(cc_idea.peak_g2m_fraction, 4),
                    "tcp_eot_g2m_sync": row["tcp_eot_g2m_sync"],
                    "delta_tcp_g2m_vs_base": row["delta_tcp_g2m_vs_base"],
                    "delta_log10_sf_g2m": round(cc.delta_log10_sf, 5),
                    "peak_g2m_fraction": round(cc.peak_g2m_fraction, 4),
                    "max_oar_ntcp": row["max_oar_ntcp"],
                    "binding_oar": bind_oar,
                    "binding_oar_eqd2_gy": row["binding_oar_eqd2_gy"],
                    "oar_feasible": oar_feas,
                })

    # Family 10 — Sealed 4c796f3 Phase 4B Adaptive Summary rows
    p4b_path = REPO_ROOT / "results" / "phase4" / "phase4b_h4_primary_safety_efficacy.json"
    p4b_sites = json.loads(p4b_path.read_text(encoding="utf-8"))["sites"]
    for cid in _ALL_6:
        s4 = p4b_sites[cid]
        n_std, d_std, _, _ = _std_params(cid)
        tax_rows.append({
            "config": cid, "family": "Family 10 - Adaptive MPC (Phase 4B)",
            "schedule_name": "Weekly_Adaptive_MPC_4c796f3",
            "pattern_desc": f"no_safe_rate={s4['no_safe_action_rate']:.4f}, V={s4['v_patients']}",
            "n_fx": n_std, "total_dose_gy": round(n_std * d_std, 3), "ott_days": "",
            "tumor_bed_gy": "", "binding_oar": "composite_copula",
            "binding_oar_eqd2_gy": "", "max_oar_ntcp": round(float(s4["hat_p_comp_mpc"]), 6),
            "oar_feasible": not bool(s4["iut_components"]["i_veto"]),
            "failure_reason": "" if not s4["iut_components"]["i_veto"] else "COMPOSITE_VETO_GT_10PCT",  # noqa: E501
            "tcp_eot_baseline": "", "p_plus_indep_baseline": round(float(s4["median_p_plus_mpc"]), 6),  # noqa: E501
            "tcp_eot_brenner_redistr": "", "tcp_eot_g2m_sync": "", "delta_tcp_g2m_vs_base": "",
            "f_blood_n": round(blood_fraction_factor(n_std), 5), "r_blood_vs_std": 1.0,
            "edic_nsclc_mid_gy": "", "edic_nsclc_low_gy": "", "edic_nsclc_high_gy": "",
            "immunogenic_window": "ADAPTIVE_MIXED", "n_fx_6_10gy": "", "n_fx_gt_12gy": "",
        })

    p_tax = _OUT_DIR / "complete_schedule_taxonomy.csv"
    with p_tax.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tax_rows[0].keys()))
        w.writeheader()
        w.writerows(tax_rows)

    p_g2m = _OUT_DIR / "g2m_interval_sweep.csv"
    with p_g2m.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(g2m_rows[0].keys()))
        w.writeheader()
        w.writerows(g2m_rows)

    summary = {
        "extension_id": "OSF_Deviation_003_Option_B",
        "producing_git_sha": _git_sha(),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "cell_cycle_tag": CELL_CYCLE_TAG,
        "edic_tag": EDIC_TAG,
        "g4_lymphopenia_threshold_gy": G4_LYMPHOPENIA_THRESHOLD_GY,
        "total_taxonomy_rows": len(tax_rows),
        "total_g2m_sweep_rows": len(g2m_rows),
        "validated_sources_sha256": _sha256_lf(MANIFEST_DIR / "option_b" / "validated_radiobiology_sources.csv"),  # noqa: E501
        "taxonomy_csv_sha256": _sha256_lf(p_tax),
        "g2m_sweep_csv_sha256": _sha256_lf(p_g2m),
    }
    (_OUT_DIR / "option_b_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")  # noqa: E501
    print(f"Option B complete: {len(tax_rows)} taxonomy rows, {len(g2m_rows)} G2/M sweep rows in {summary['elapsed_sec']:.2f}s")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
