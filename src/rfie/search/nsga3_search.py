"""GPU-batched 5-seed NSGA-III engine with factorized physics & transactional vaulting."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch

from rfie.ledger.schedule_vault import ScheduleRecord, ScheduleVault
from rfie.search.nsga3_utils import (
    approx_normalized_hypervolume_qmc,
    das_dennis_directions,
    nsga3_select,
)
from rfie.search.tier2_eval import ConfigGpuContext, evaluate_batch_for_config
from rfie.search.tier2_init import (
    ScheduleGenome,
    crossover_and_mutate,
    init_nsga3_population,
    pack_genomes_padded,
)

_CONFIG_NOBJ: dict[str, int] = {
    "1A_HNSCC_Pure": 6, "1B_HNSCC_Hybrid": 7, "2A_NSCLC_Belderbos_RT": 6,
    "2B_NSCLC_Huang_CRT": 6, "3_PROSTATE": 5, "4_GBM": 5,
}


def _vault_append_batch(
    vault: ScheduleVault | None,
    genomes: list[ScheduleGenome],
    ev: dict[str, Any],
    config_id: str,
    lens: str,
    domain: str,
) -> None:
    if vault is None:
        return
    for i, g in enumerate(genomes):
        is_f = bool(ev["is_feasible"][i])
        payload = {
            "d": [round(float(x), 6) for x in g.doses],
            "t": [round(float(x), 6) for x in g.to_start_times()],
            "dr": [round(float(x), 4) for x in g.dose_rates],
            "log10_n_surv": round(float(ev["log10_n_surv"][i]), 6),
        }
        if ev["n47_p_plus_mean"] is not None:
            payload["p_plus_indep_n47_mean"] = round(float(ev["n47_p_plus_mean"][i]), 6)
            payload["feasible_frac_47"] = round(float(ev["n47_feas_frac"][i]), 6)
        vault.append(ScheduleRecord(
            schedule_id=g.schedule_id(), site_config=config_id, lens=lens, domain=domain,
            n_active=g.n_active, ott_days=float(ev["ott_days"][i]),
            max_dose_gy=float(np.max(g.doses)), is_feasible=is_f,
            rejection_reason="" if is_f else "CAP_EXCEEDED",
            tcp_eot=float(ev["tcp_eot"][i]), p_plus_indep=float(ev["p_plus_indep"][i]),
            max_oar_ntcp=float(ev["max_oar_ntcp"][i]),
            payload_json=json.dumps(payload, separators=(",", ":"), sort_keys=True),
        ))


def run_nsga3_config_domain(
    ctx: ConfigGpuContext,
    domain: str,
    seeds_rows: list[dict[str, Any]],
    *,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
    pop_size: int = 512,
    min_gen: int = 100,
    max_gen: int = 400,
    hv_patience: int = 50,
    hv_tol: float = 1e-4,
    vault: ScheduleVault | None = None,
) -> dict[str, Any]:
    """Run concurrent multi-seed NSGA-III for one (config_id, domain) pair."""
    t0 = time.perf_counter()
    n_obj = _CONFIG_NOBJ[ctx.config_id]
    ref_dirs = das_dennis_directions(n_obj, p_div=4 if n_obj <= 6 else 3)
    rngs = [np.random.default_rng(s + 1000) for s in seeds]
    pops = [
        init_nsga3_population(ctx.config_id, domain, s, seeds_rows, pop_size=pop_size)
        for s in seeds
    ]
    n_s = len(seeds)
    d_p, t_p, dr_p, m_p = pack_genomes_padded([g for p in pops for g in p])
    ev_init = evaluate_batch_for_config(ctx, d_p, t_p, dr_p, m_p)
    for si, sd in enumerate(seeds):
        sl = slice(si * pop_size, (si + 1) * pop_size)
        _vault_append_batch(
            vault, pops[si],
            {k: (v[sl] if v is not None else None) for k, v in ev_init.items()},
            ctx.config_id, f"tier2_nsga3_seed{sd}", domain,
        )

    pop_objs = [ev_init["objs"][i * pop_size : (i + 1) * pop_size] for i in range(n_s)]
    pop_cv = [ev_init["cv"][i * pop_size : (i + 1) * pop_size] for i in range(n_s)]
    pop_ev: list[dict[str, np.ndarray | None]] = [
        {k: (v[i * pop_size : (i + 1) * pop_size] if v is not None else None)
         for k, v in ev_init.items()}
        for i in range(n_s)
    ]
    hv_init = [approx_normalized_hypervolume_qmc(pop_objs[i], pop_cv[i]) for i in range(n_s)]
    hv_hist = [[hv_init[i][0]] for i in range(n_s)]
    hv_se_last = [hv_init[i][1] for i in range(n_s)]
    gens_run, stop_reason = 0, "max_gen_reached"
    eff_tol = hv_tol
    for gen in range(1, max_gen + 1):
        tg0 = time.perf_counter()
        gens_run = gen
        off_pops = [
            [crossover_and_mutate(
                pops[si][int(rngs[si].integers(0, pop_size))],
                pops[si][int(rngs[si].integers(0, pop_size))], domain, rngs[si],
            ) for _ in range(pop_size)]
            for si in range(n_s)
        ]
        od, ot, odr, om = pack_genomes_padded([g for ch in off_pops for g in ch])
        ev_off = evaluate_batch_for_config(ctx, od, ot, odr, om)
        for si, sd in enumerate(seeds):
            sl = slice(si * pop_size, (si + 1) * pop_size)
            sub_ev = {k: (v[sl] if v is not None else None) for k, v in ev_off.items()}
            _vault_append_batch(
                vault, off_pops[si], sub_ev, ctx.config_id, f"tier2_nsga3_seed{sd}", domain
            )
            comb_g = pops[si] + off_pops[si]
            comb_objs = np.vstack([pop_objs[si], sub_ev["objs"]])
            comb_cv = np.concatenate([pop_cv[si], sub_ev["cv"]])
            keep = nsga3_select(comb_objs, comb_cv, ref_dirs, pop_size, rngs[si])
            pops[si] = [comb_g[int(k)] for k in keep]
            pop_objs[si], pop_cv[si] = comb_objs[keep], comb_cv[keep]
            merged_ev: dict[str, np.ndarray | None] = {}
            for k in ("is_feasible", "tcp_eot", "log10_n_surv", "p_plus_indep",
                      "max_oar_ntcp", "ott_days", "n47_p_plus_mean", "n47_feas_frac"):
                a, b = pop_ev[si][k], sub_ev[k]
                merged_ev[k] = (
                    np.concatenate([a, b])[keep] if (a is not None and b is not None) else None
                )
            pop_ev[si] = merged_ev
            hv_m, hv_se = approx_normalized_hypervolume_qmc(pop_objs[si], pop_cv[si])
            hv_hist[si].append(hv_m)
            hv_se_last[si] = hv_se
        if gen % 25 == 0 or gen == max_gen:
            dt_g = time.perf_counter() - tg0
            hv_m = float(np.mean([hv_hist[si][-1] for si in range(n_s)]))
            n_feas = int(sum(int((pop_cv[si] <= 0.0).sum()) for si in range(n_s)))
            v_gb = (
                float(torch.cuda.max_memory_allocated(ctx.dev) / (1024**3))
                if ctx.dev.type == "cuda" else 0.0
            )
            print(
                f"  [NSGA-III {ctx.config_id}/{domain}] gen={gen}/{max_gen} | "
                f"sec/gen={dt_g:.2f} | hv={hv_m:.4f} | feas={n_feas} | vram={v_gb:.2f}GB",
                flush=True,
            )
        eff_tol = max(hv_tol, 2.0 * max(hv_se_last, default=0.0))
        if gen >= min_gen and len(hv_hist[0]) > hv_patience and all(
            (hv_hist[si][-1] - hv_hist[si][-1 - hv_patience]) < eff_tol for si in range(n_s)
        ):
            stop_reason = f"hv_plateau_tol_{eff_tol:.6f}"
            break

    elites_by_id: dict[str, dict[str, Any]] = {}
    for si in range(n_s):
        ev_s = pop_ev[si]
        is_f, ott_a, tcp_a = ev_s["is_feasible"], ev_s["ott_days"], ev_s["tcp_eot"]
        l10_a, pp_a, mn_a = ev_s["log10_n_surv"], ev_s["p_plus_indep"], ev_s["max_oar_ntcp"]
        assert is_f is not None and ott_a is not None and tcp_a is not None
        assert l10_a is not None and pp_a is not None and mn_a is not None
        n47_pp, n47_ff = ev_s["n47_p_plus_mean"], ev_s["n47_feas_frac"]
        for idx, g in enumerate(pops[si]):
            if not bool(is_f[idx]):
                continue
            sid = g.schedule_id()
            if sid not in elites_by_id:
                elites_by_id[sid] = {
                    "schedule_id": sid, "site_config": ctx.config_id, "domain": domain,
                    "genome": g, "n_active": g.n_active, "ott_days": float(ott_a[idx]),
                    "max_dose_gy": float(np.max(g.doses)), "tcp_eot": float(tcp_a[idx]),
                    "log10_n_surv": float(l10_a[idx]), "p_plus_indep": float(pp_a[idx]),
                    "max_oar_ntcp": float(mn_a[idx]),
                    "n47_p_plus_mean": float(n47_pp[idx]) if n47_pp is not None else None,
                    "n47_feas_frac": float(n47_ff[idx]) if n47_ff is not None else None,
                }
    elites = sorted(elites_by_id.values(), key=lambda r: str(r["schedule_id"]))
    champ = (
        max(elites, key=lambda r: (r["p_plus_indep"], -r["log10_n_surv"], r["schedule_id"]))
        if elites else None
    )
    return {
        "config_id": ctx.config_id, "domain": domain, "gens_run": gens_run,
        "stop_reason": stop_reason, "elapsed_sec": round(time.perf_counter() - t0, 3),
        "feasible_elite_count": len(elites),
        "final_hv_by_seed": [round(hv_hist[si][-1], 6) for si in range(n_s)],
        "final_hv_se_by_seed": [round(hv_se_last[si], 6) for si in range(n_s)],
        "hv_tol_effective": round(eff_tol, 6),
        "top_champion": {k: v for k, v in champ.items() if k != "genome"} if champ else None,
        "elites": elites,
    }
