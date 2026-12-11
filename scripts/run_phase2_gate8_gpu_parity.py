"""Phase 2 Gate 8: RTX 4060 PyTorch CUDA vs. CPU float64 parity & VRAM envelope audit."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gate8_step2 import run_step2_gate8_checks
from rfie.config import AUDIT_DIR, MANIFEST_DIR, PREREG_LOCK_DIR
from rfie.physics import (
    check_w95_5_attainability_cuda,
    eval_christianen_logistic_cuda,
    eval_huang_logistic_cuda,
    eval_lkb_ntcp_cuda,
    eval_p_plus_indep_cuda,
    eval_survival_indrep_cuda,
    eval_survival_lq_cuda,
    eval_survival_lql_cuda,
    eval_survival_usc_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    load_tier_b_moderate_dvhs,
    markov_lea_catcheside_cuda,
    scale_q_eff_bins,
    simulate_tumor_ode_cuda,
)


def _load_prereg_mod() -> Any:
    spec = importlib.util.spec_from_file_location(
        "verify_rfie_v3_4_9a", PREREG_LOCK_DIR / "verify_rfie_v3_4_9a.py"
    )
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.MANIFEST_DIR = MANIFEST_DIR
    return mod
def _generate_diverse_batch(
    batch_size: int = 10_000, max_fx: int = 45, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate seeded batch across 5 schedule regimes (B=10,000, n<=45)."""
    rng = np.random.default_rng(seed)
    d = np.zeros((batch_size, max_fx), dtype=np.float64)
    t = np.zeros((batch_size, max_fx), dtype=np.float64)
    dr = np.full((batch_size, max_fx), 360.0, dtype=np.float64)
    mask = np.zeros((batch_size, max_fx), dtype=bool)
    seg = batch_size // 5
    for idx in range(batch_size):
        reg = min(4, idx // seg)
        gaps: Any
        if reg == 0:
            n_fx = int(rng.integers(5, 36))
            doses, rates = rng.uniform(1.5, 7.8, n_fx), rng.uniform(240.0, 600.0, n_fx)
            gaps = rng.choice([24.0, 48.0, 72.0], n_fx - 1, p=[0.7, 0.1, 0.2])
        elif reg == 1:
            n_fx = int(rng.integers(3, 11))
            doses, rates = rng.uniform(8.1, 17.5, n_fx), rng.uniform(300.0, 900.0, n_fx)
            gaps = rng.uniform(24.0, 72.0, n_fx - 1)
        elif reg == 2:
            n_fx = int(rng.integers(5, 21))
            doses = rng.uniform(1.8, 6.0, n_fx)
            rates, gaps = np.full(n_fx, 1.0e9), np.full(n_fx - 1, 24.0)
        elif reg == 3:
            n_fx = int(rng.integers(10, 41))
            doses, rates = rng.uniform(1.1, 1.8, n_fx), np.full(n_fx, 360.0)
            gaps = np.array([4.0 if (k % 2 == 0) else 20.0 for k in range(n_fx - 1)])
        else:
            n_fx = int(rng.integers(25, 45))
            doses, rates = rng.uniform(1.8, 2.5, n_fx), np.full(n_fx, 360.0)
            gaps = np.array([72.0 if (k % 5 == 4) else 24.0 for k in range(n_fx - 1)])
        d[idx, :n_fx], dr[idx, :n_fx], mask[idx, :n_fx] = doses, rates, True
        t[idx, 1:n_fx] = np.cumsum(doses[:-1] / rates[:-1] + gaps)
    return d, t, dr, mask


def _timed_call(dev: torch.device | None, fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    if dev is not None:
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    if dev is not None:
        torch.cuda.synchronize(dev)
    return res, time.perf_counter() - t0


def _err_pair(test_t: Tensor, ref_t: Tensor) -> dict[str, float]:
    diff = torch.abs(test_t.to(torch.float64).cpu() - ref_t.to(torch.float64).cpu())
    denom = torch.clamp(torch.abs(ref_t.to(torch.float64).cpu()), min=1.0)
    return {
        "max_abs_diff": float(diff.max().item()), "max_rel_diff": float((diff / denom).max().item())
    }


def _site_configs(
    tb: dict[str, dict[str, Any]]
) -> dict[str, tuple[str, list[tuple[str, str, Tensor, Tensor]]]]:
    def tbp(k: str) -> tuple[Tensor, Tensor]:
        s, v = tb[k]["s_Ok"], tb[k]["v_Ok"]
        return torch.tensor(s, dtype=torch.float64), torch.tensor(v, dtype=torch.float64)

    su, vu = torch.linspace(0.08, 0.75, 20, dtype=torch.float64), torch.full((20,), 0.05)
    h4 = [(o, "lkb", su * c, vu) for o, c in (
        ("spinal_cord", 0.6), ("brainstem", 0.55), ("parotid_contralateral", 0.45), ("larynx", 0.65)
    )]
    ns = [(o, "lkb", *tbp(f"NSCLC_{o}")) for o in ("normal_lungs", "spinal_cord", "pericardium")]
    p_oars = [(o, "lkb", *tbp(f"PROSTATE_{o}")) for o in (
        "rectum", "urinary_bladder", "femoral_head_worst")]
    g_oars = [(o, "lkb", *tbp(f"GBM_{o}")) for o in ("brainstem", "optic_pathway", "normal_brain")]
    return {
        "1A_HNSCC_Pure": ("HNSCC", h4),
        "1B_HNSCC_Hybrid": (
            "HNSCC",
            [*h4, ("swallowing_spcm_sgl", "christianen", *tbp("HNSCC_HYBRID_swallowing_spcm"))],
        ),
        "2A_NSCLC_Belderbos_RT": (
            "NSCLC",
            [*ns, ("esophagus_acute_rt_alone_belderbos2005", "lkb",
                   *tbp("NSCLC_esophagus_acute"))],
        ),
        "2B_NSCLC_Huang_CRT": (
            "NSCLC",
            [*ns, ("esophagus_acute_crt_huang2012", "huang", *tbp("NSCLC_esophagus_acute"))],
        ),
        "3_PROSTATE": ("PROSTATE", p_oars),
        "4_GBM": ("GBM", g_oars),
    }


def main() -> int:
    """Execute Gate 8 on local RTX 4060 CUDA and emit audits/phase2_gate8_gpu_parity.json."""
    if not torch.cuda.is_available():
        print("HARD FAILURE: CUDA GPU is required for Phase 2 Gate 8.")
        return 1

    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_all = time.perf_counter()
        d_np, t_np, dr_np, m_np = _generate_diverse_batch(10_000, 45, seed=2026)
        prereg = _load_prereg_mod()
        tk_dict = load_site_kinetics_dict()
        ntcp_specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
        tb_dvhs = load_tier_b_moderate_dvhs()
        d_c, t_c = torch.tensor(d_np), torch.tensor(t_np)
        dr_c, m_c = torch.tensor(dr_np), torch.tensor(m_np)
        d64, t64, dr64, m64 = d_c.to(dev), t_c.to(dev), dr_c.to(dev), m_c.to(dev)
        d32, t32, dr32 = d64.to(torch.float32), t64.to(torch.float32), dr64.to(torch.float32)
        _ = markov_lea_catcheside_cuda(d32[:32], t32[:32], dr32[:32], 2.0, m64[:32])
        torch.cuda.synchronize(dev)
        rc64, rep_cpu_sec = _timed_call(None, markov_lea_catcheside_cuda, d_c, t_c, dr_c, 2.0, m_c)
        rg64, rep_gpu64_sec = _timed_call(dev, markov_lea_catcheside_cuda, d64, t64, dr64, 2.0, m64)
        rg32, rep_gpu32_sec = _timed_call(dev, markov_lea_catcheside_cuda, d32, t32, dr32, 2.0, m64)
        rep_sec = rep_cpu_sec + rep_gpu64_sec + rep_gpu32_sec
        s_test = torch.linspace(0.05, 1.0, 20, dtype=torch.float64, device=dev)
        scale_err = float(torch.abs(
            scale_q_eff_bins(s_test, rg64.q_eff_total)
            - (s_test.unsqueeze(0) ** 2) * rg64.q_eff_total.unsqueeze(-1)
        ).max().item())
        ref_idx = np.linspace(0, 9999, 250, dtype=int)
        q_sc = torch.tensor([
            prereg.q_eff_markov(d_np[i, m_np[i]], t_np[i, m_np[i]], dr_np[i, m_np[i]], 2.0)
            for i in ref_idx
        ])
        surv_metrics: dict[str, Any] = {}
        surv_calls: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = [
            ("LQ", eval_survival_lq_cuda, (0.35, 0.035, 1.0), {}),
            ("LQL", eval_survival_lql_cuda, (0.35, 0.035, 1.0, 0.12), {}),
            ("USC_C0", eval_survival_usc_cuda, (0.35, 0.035, 1.0, 6.2), {"mode": "C0"}),
            ("USC_C1", eval_survival_usc_cuda, (0.35, 0.035, 1.0, 6.2), {"mode": "C1"}),
            ("IndRep", eval_survival_indrep_cuda, (0.25, 3.0, 0.18, 0.025, 1.0), {}),
        ]
        for sname, sfn, sp_args, sp_kw in surv_calls:
            sc = sfn(d_c, t_c, dr_c, *sp_args, mask=m_c, **sp_kw)
            sg64 = sfn(d64, t64, dr64, *sp_args, mask=m64, **sp_kw)
            sg32 = sfn(d32, t32, dr32, *sp_args, mask=m64, **sp_kw)
            assert bool(torch.all(torch.isfinite(sg64.cumulative_neg_ln_sf)))
            assert bool(torch.all(torch.isfinite(sg32.cumulative_neg_ln_sf)))
            c_ref, g64_v, g32_v = (
                sc.cumulative_neg_ln_sf, sg64.cumulative_neg_ln_sf, sg32.cumulative_neg_ln_sf
            )
            surv_metrics[sname] = {
                "uses_geff_approximation": sg64.uses_geff_approximation,
                "cuda_f64_vs_cpu_f64": _err_pair(g64_v, c_ref),
                "cuda_f32_vs_cpu_f64": _err_pair(g32_v, c_ref),
            }

        ode_metrics: dict[str, Any] = {}
        prereg_tk = prereg.load_tumor_kinetics_manifest()
        sub_idx = np.linspace(0, 9999, 60, dtype=int)
        ode_cpu_sec, ode_gpu64_sec, ode_gpu32_sec = 0.0, 0.0, 0.0
        tcp_c, tcp64, tcp32 = {}, {}, {}
        for site in ("HNSCC", "NSCLC", "PROSTATE", "GBM"):
            kin = tk_dict[site]
            oc, dt_c = _timed_call(None, simulate_tumor_ode_cuda, d_c, t_c, dr_c, kin, mask=m_c)
            o64, dt_64 = _timed_call(dev, simulate_tumor_ode_cuda, d64, t64, dr64, kin, mask=m64)
            o32, dt_32 = _timed_call(dev, simulate_tumor_ode_cuda, d32, t32, dr32, kin, mask=m64)
            ode_cpu_sec += dt_c
            ode_gpu64_sec += dt_64
            ode_gpu32_sec += dt_32
            tcp_c[site], tcp64[site], tcp32[site] = oc.tcp_eot, o64.tcp_eot, o32.tcp_eot
            sc_tcp = torch.tensor([
                prereg.sim_hybrid_ode(
                    d_np[i, m_np[i]], t_np[i, m_np[i]], dr_np[i, m_np[i]], prereg_tk, site=site
                )[1] for i in sub_idx
            ])
            sgl_tcp = torch.tensor([
                float(simulate_tumor_ode_cuda(
                    d64[i:i + 1, m64[i]], t64[i:i + 1, m64[i]], dr64[i:i + 1, m64[i]], kin
                ).tcp_eot[0].item()) for i in sub_idx[:20]
            ])
            assert bool(torch.all(torch.isfinite(o64.tcp_eot)))
            assert bool(torch.all(torch.isfinite(o32.tcp_eot)))
            ode_metrics[site] = {
                "cuda_f64_vs_cpu_f64": _err_pair(o64.tcp_eot, oc.tcp_eot),
                "cuda_f32_vs_cpu_f64": _err_pair(o32.tcp_eot, oc.tcp_eot),
                "cuda_f64_batched_vs_prereg_sub60": _err_pair(o64.tcp_eot[sub_idx].cpu(), sc_tcp),
                "cuda_f64_single_vs_prereg_sub20": _err_pair(sgl_tcp, sc_tcp[:20]),
                "max_mass_conservation_err_f64": o64.max_mass_conservation_err,
                "max_vol_jump_f64": o64.max_vol_jump,
            }
        ode_sec = ode_cpu_sec + ode_gpu64_sec + ode_gpu32_sec

        ntcp_metrics: dict[str, Any] = {}
        s_sgl = torch.tensor(tb_dvhs["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=torch.float64)
        v_sgl = torch.tensor(tb_dvhs["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=torch.float64)
        for cid, (site, oars) in _site_configs(tb_dvhs).items():
            nc, ng64, ng32 = {}, {}, {}
            for oid, kind, so, vo in oars:
                so64, vo64 = so.to(dev), vo.to(dev)
                so32, vo32 = so.to(dev, torch.float32), vo.to(dev, torch.float32)
                if kind == "lkb":
                    sp = ntcp_specs[(site, oid)]
                    assert sp.td50_gy and sp.m_val and sp.n_val
                    args = (sp.td50_gy, sp.m_val, sp.n_val, sp.rho_o_gy, sp.t_half_o_h)
                    nc[oid] = eval_lkb_ntcp_cuda(d_c, t_c, dr_c, so, vo, *args, m_c)[0]
                    ng64[oid] = eval_lkb_ntcp_cuda(d64, t64, dr64, so64, vo64, *args, m64)[0]
                    ng32[oid] = eval_lkb_ntcp_cuda(d32, t32, dr32, so32, vo32, *args, m64)[0]
                elif kind == "christianen":
                    nc[oid] = eval_christianen_logistic_cuda(d_c, so, vo, s_sgl, v_sgl, m_c)
                    ng64[oid] = eval_christianen_logistic_cuda(
                        d64, so64, vo64, s_sgl.to(dev), v_sgl.to(dev), m64)
                    ng32[oid] = eval_christianen_logistic_cuda(
                        d32, so32, vo32, s_sgl.to(dev, torch.float32),
                        v_sgl.to(dev, torch.float32), m64)
                else:
                    nc[oid] = eval_huang_logistic_cuda(d_c, so, vo, m_c)
                    ng64[oid] = eval_huang_logistic_cuda(d64, so64, vo64, m64)
                    ng32[oid] = eval_huang_logistic_cuda(d32, so32, vo32, m64)
            pc = eval_p_plus_indep_cuda(tcp_c[site], nc)
            pg64 = eval_p_plus_indep_cuda(tcp64[site], ng64)
            pg32 = eval_p_plus_indep_cuda(tcp32[site], ng32)
            ntcp_metrics[cid] = {
                "p_plus_cuda_f64_vs_cpu_f64": _err_pair(pg64, pc),
                "p_plus_cuda_f32_vs_cpu_f64": _err_pair(pg32, pc),
                "max_oar_abs_f32": max(_err_pair(ng32[o], nc[o])["max_abs_diff"] for o in nc),
            }

        esoph = tb_dvhs["NSCLC_esophagus_acute"]
        z_h = eval_huang_logistic_cuda(
            torch.zeros((1, 1), dtype=torch.float64, device=dev),
            torch.tensor(esoph["s_Ok"], dtype=torch.float64, device=dev),
            torch.tensor(esoph["v_Ok"], dtype=torch.float64, device=dev),
        )
        zh_map = {"esophagus_acute_crt_huang2012": z_h}
        h_att, h_msg, h_zero = check_w95_5_attainability_cuda(zh_map)
        step2_payload, step2_ok = run_step2_gate8_checks(
            dev, d_c, t_c, dr_c, m_c, d64, t64, dr64, d32, t32, dr32, m64
        )
        torch.cuda.synchronize(dev)
        peak_vram_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3))
        total_sec = time.perf_counter() - t_all
    re64 = _err_pair(rg64.q_eff_total, rc64.q_eff_total)
    re32 = _err_pair(rg32.q_eff_total, rc64.q_eff_total)
    rep_prereg = _err_pair(rg64.q_eff_total[ref_idx].cpu(), q_sc)
    surv_ok = all(
        v["cuda_f64_vs_cpu_f64"]["max_abs_diff"] < 1e-11
        and v["cuda_f32_vs_cpu_f64"]["max_rel_diff"] < 1e-5
        for v in surv_metrics.values()
    )
    ode_ok = all(
        v["cuda_f64_vs_cpu_f64"]["max_abs_diff"] < 1e-11
        and v["cuda_f32_vs_cpu_f64"]["max_abs_diff"] < 1e-5
        and v["cuda_f64_single_vs_prereg_sub20"]["max_abs_diff"] < 1e-11
        and v["cuda_f64_batched_vs_prereg_sub60"]["max_abs_diff"] < 1e-6
        for v in ode_metrics.values()
    )
    ntcp_ok = all(
        v["p_plus_cuda_f64_vs_cpu_f64"]["max_abs_diff"] < 1e-11
        and v["p_plus_cuda_f32_vs_cpu_f64"]["max_abs_diff"] < 1e-5
        for v in ntcp_metrics.values()
    )
    gate8_pass = (
        len(caught) == 0 and peak_vram_gb < 4.5 and scale_err < 1e-11
        and re64["max_abs_diff"] < 1e-11 and re32["max_rel_diff"] < 1e-5
        and rep_prereg["max_rel_diff"] < 1e-11 and surv_ok and ode_ok and ntcp_ok and step2_ok
        and (not h_att and "UNATTAINABLE_BASELINE_GT_5PCT" in h_msg)
    )
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0], "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "gpu_device": torch.cuda.get_device_name(dev),
        "batch_size": 10_000, "max_fractions": 45, "peak_vram_gb": round(peak_vram_gb, 6),
        "vram_limit_gb": 4.5, "warnings_count": len(caught),
        "total_elapsed_sec": round(total_sec, 3),
        "repair_kernel": {
            "elapsed_sec": round(rep_sec, 4), "cpu_f64_sec": round(rep_cpu_sec, 4),
            "cuda_f64_sec": round(rep_gpu64_sec, 4), "cuda_f32_sec": round(rep_gpu32_sec, 4),
            "cuda_f64_throughput_schedules_per_sec": round(10_000 / max(1e-6, rep_gpu64_sec), 1),
            "cuda_f32_throughput_schedules_per_sec": round(10_000 / max(1e-6, rep_gpu32_sec), 1),
            "cuda_f64_vs_cpu_f64": re64, "cuda_f32_vs_cpu_f64": re32,
            "cuda_f64_vs_prereg_scalar250": rep_prereg, "proportional_scaling_max_err": scale_err,
        },
        "survival_kernels": surv_metrics,
        "tumor_ode_all_4_sites": {
            "elapsed_sec": round(ode_sec, 3), "cpu_f64_sec": round(ode_cpu_sec, 3),
            "cuda_f64_sec": round(ode_gpu64_sec, 3), "cuda_f32_sec": round(ode_gpu32_sec, 3),
            "cuda_f64_throughput_schedules_per_sec": round(40_000 / max(1e-6, ode_gpu64_sec), 1),
            "cuda_f32_throughput_schedules_per_sec": round(40_000 / max(1e-6, ode_gpu32_sec), 1),
            "sites": ode_metrics,
        },
        "ntcp_6_non_pooled_configs": ntcp_metrics,
        "huang_2012_w95_5_check": {
            "attainable": h_att, "status": h_msg, "zero_dose_ntcp": round(h_zero, 6),
        },
        "step2_verification": step2_payload,
        "gate8_pass": gate8_pass,
    }
    out_path = AUDIT_DIR / "phase2_gate8_gpu_parity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Gate 8 ({report['gpu_device']}) | vram={peak_vram_gb:.4f} GB | pass={gate8_pass}")
    return 0 if gate8_pass else 1
if __name__ == "__main__":
    raise SystemExit(main())
