"""Level 2 Module 4: Warm-started multi-seed Track A/B NSGA-III + 4D MAP-Elites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rfie.level2.l2_cohorts import L2Cohort
from rfie.level2.l2_exhaustive_generator import ScheduleSpec
from rfie.level2.l2_physics_core import eval_g2m_anchored_batch, evaluate_l2_batch
from rfie.search.nsga3_utils import das_dennis_directions, nsga3_select

_DOSE_RATES: tuple[float, ...] = (60.0, 360.0, 1440.0)


@dataclass
class FreeFormGenome:
    """Full-variable genome: per-fx dose, active count, dark gaps >=4 h, active dose rate."""

    doses: np.ndarray
    gaps_h: np.ndarray
    dose_rate: float

    def starts_h(self) -> np.ndarray:
        t = np.zeros(self.doses.size, dtype=np.float64)
        for i in range(1, self.doses.size):
            t[i] = t[i - 1] + self.doses[i - 1] / max(self.dose_rate, 1e-6) + self.gaps_h[i - 1]
        return t


def _clamp_genome(
    g: FreeFormGenome, d_lo: float, d_hi: float, max_ott_h: float = 56.0 * 24.0
) -> FreeFormGenome:
    d = np.clip(g.doses, d_lo, d_hi)
    gaps = np.clip(g.gaps_h, 4.001, 168.0)
    ott = float(np.sum(gaps) + np.sum(d[:-1]) / max(g.dose_rate, 1e-6))
    if ott > max_ott_h and float(np.sum(gaps)) > 0.0:
        min_gaps = 4.001 * gaps.size
        avail = max(max_ott_h - float(np.sum(d[:-1])) / max(g.dose_rate, 1e-6) - min_gaps, 0.0)
        excess = np.maximum(gaps - 4.001, 0.0)
        if float(np.sum(excess)) > 0.0:
            gaps = 4.001 + excess * (avail / float(np.sum(excess)))
    return FreeFormGenome(d, gaps, g.dose_rate)


def _spec_to_genome(sc: ScheduleSpec, d_lo: float, d_hi: float) -> FreeFormGenome:
    d = np.asarray(sc.doses, dtype=np.float64)
    t = np.asarray(sc.starts_h, dtype=np.float64)
    dr = float(sc.dose_rates_gy_h[0])
    gaps = np.array([max(4.0, t[i] - (t[i - 1] + d[i - 1] / max(dr, 1e-6))) for i in range(1, d.size)], dtype=np.float64)  # noqa: E501
    return _clamp_genome(FreeFormGenome(d, gaps, dr), d_lo, d_hi)


def _sample_initial_pop(
    rng: np.random.Generator, n_pop: int, d_lo: float, d_hi: float,
    warm_specs: list[ScheduleSpec] | None = None,
) -> list[FreeFormGenome]:
    pop: list[FreeFormGenome] = []
    if warm_specs:
        n_warm = min(len(warm_specs), max(1, n_pop // 2))
        for sc in warm_specs[:n_warm]:
            pop.append(_spec_to_genome(sc, d_lo, d_hi))
    while len(pop) < n_pop:
        nf = int(rng.integers(5, 46))
        shape = int(rng.integers(0, 4))
        if shape == 0:
            d = rng.uniform(d_lo, min(d_hi, 4.5), size=nf)
        elif shape == 1:
            d = np.linspace(rng.uniform(d_lo, 2.5), rng.uniform(2.0, min(d_hi, 7.5)), nf)
        elif shape == 2:
            d = np.linspace(rng.uniform(2.0, min(d_hi, 7.5)), rng.uniform(d_lo, 2.5), nf)
        else:
            d = rng.uniform(max(d_lo, 3.0), d_hi, size=min(nf, 12))
            nf = d.size
        gaps = rng.choice([4.0, 6.0, 8.0, 12.0, 24.0, 48.0, 72.0], size=max(0, nf - 1))
        dr = float(rng.choice(_DOSE_RATES))
        pop.append(_clamp_genome(FreeFormGenome(d, gaps.astype(np.float64), dr), d_lo, d_hi))
    return pop


def _mutate_crossover(
    parents: list[FreeFormGenome], rng: np.random.Generator, n_off: int, d_lo: float, d_hi: float
) -> list[FreeFormGenome]:
    off: list[FreeFormGenome] = []
    for _ in range(n_off):
        p1 = parents[int(rng.integers(0, len(parents)))]
        p2 = parents[int(rng.integers(0, len(parents)))]
        n_tgt = int(np.clip(int(p1.doses.size if rng.random() < 0.7 else p2.doses.size) + int(rng.integers(-2, 3)), 5, 50))  # noqa: E501
        d1 = np.interp(np.linspace(0, 1, n_tgt), np.linspace(0, 1, p1.doses.size), p1.doses)
        d2 = np.interp(np.linspace(0, 1, n_tgt), np.linspace(0, 1, p2.doses.size), p2.doses)
        w = float(rng.random())
        d = w * d1 + (1.0 - w) * d2 + rng.normal(0.0, 0.35, size=n_tgt)
        g_src = p1.gaps_h if rng.random() < 0.5 else p2.gaps_h
        gaps = np.interp(np.linspace(0, 1, n_tgt - 1), np.linspace(0, 1, g_src.size), g_src) if g_src.size > 0 else np.full(n_tgt - 1, 24.0)  # noqa: E501
        dr = float(rng.choice(_DOSE_RATES)) if rng.random() < 0.15 else p1.dose_rate
        off.append(_clamp_genome(FreeFormGenome(d, gaps + rng.normal(0.0, 4.0, size=n_tgt - 1), dr), d_lo, d_hi))  # noqa: E501
    return off


def _pack_genomes(
    pop: list[FreeFormGenome], dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b_sz = len(pop)
    max_n = max(g.doses.size for g in pop)
    d_np = np.zeros((b_sz, max_n), dtype=np.float64)
    t_np = np.zeros((b_sz, max_n), dtype=np.float64)
    dr_np = np.full((b_sz, max_n), 360.0, dtype=np.float64)
    m_np = np.zeros((b_sz, max_n), dtype=bool)
    for i, g in enumerate(pop):
        k = g.doses.size
        d_np[i, :k], t_np[i, :k], dr_np[i, :k], m_np[i, :k] = g.doses, g.starts_h(), g.dose_rate, True  # noqa: E501
    return (
        torch.tensor(d_np, dtype=torch.float64, device=dev),
        torch.tensor(t_np, dtype=torch.float64, device=dev),
        torch.tensor(dr_np, dtype=torch.float64, device=dev),
        torch.tensor(m_np, dtype=torch.bool, device=dev),
    )


def _archive_4d_key(
    g: FreeFormGenome, ott_days: float, imm_val: float, imm_max: float
) -> tuple[int, int, int, int]:
    d = np.sort(np.maximum(g.doses, 0.0))
    n, tot = d.size, max(float(np.sum(d)), 1e-12)
    gini = float((2.0 * np.sum(np.arange(1, n + 1) * d) / (n * tot)) - (n + 1.0) / n)
    t = g.starts_h()
    com = float(np.sum(t * g.doses) / tot) / max(float(t[-1]), 1.0) if n > 1 else 0.5
    return (
        int(np.clip(gini / 0.125, 0, 3)), int(np.clip(com * 4.0, 0, 3)),
        int(np.clip((ott_days / 56.0) * 4.0, 0, 3)),
        int(np.clip((imm_val / max(imm_max, 1e-6)) * 4.0, 0, 3)),
    )


def _eval_s_std_baseline(cohort: L2Cohort, dev: torch.device) -> dict[str, Any]:
    d_s = np.full(cohort.n_std, cohort.d_std_gy, dtype=np.float64)
    t_s = np.array([((i // 5) * 7 + (i % 5)) * 24.0 for i in range(cohort.n_std)], dtype=np.float64)
    dr_s = np.full(cohort.n_std, 360.0, dtype=np.float64)
    m_s = np.ones(cohort.n_std, dtype=bool)
    ev = evaluate_l2_batch(
        torch.tensor(d_s[None, :], dtype=torch.float64, device=dev),
        torch.tensor(t_s[None, :], dtype=torch.float64, device=dev),
        torch.tensor(dr_s[None, :], dtype=torch.float64, device=dev),
        torch.tensor(m_s[None, :], dtype=torch.bool, device=dev), cohort,
    )
    return {
        "max_oar_ntcp": float(ev.max_oar_ntcp.item()),
        "cohort_p50_max_oar_ntcp": float(ev.cohort_p50_max_oar_ntcp.item()),
        "pct_patients_oar_feasible": float(ev.pct_patients_oar_feasible.item()),
        "immune_exposure": float(ev.immune_exposure.item()),
        "p_plus_indep": float(ev.p_plus_indep.item()),
        "tcp_eot": float(ev.tcp_eot.item()),
        "oar_ntcp_by_organ": {k: float(v.item()) for k, v in ev.oar_ntcp_by_organ.items()},
    }


def compute_track_b_violation(ott_days: np.ndarray, min_dark_gap_h: np.ndarray) -> np.ndarray:
    """Track B feasibility penalty requiring OTT >= 4.0 d AND min dark gap >= 4.0 h (M-07)."""
    return np.maximum(4.0 - ott_days, 0.0) + np.maximum(4.0 - min_dark_gap_h, 0.0)


def run_l2_track_nsga3(
    cohort: L2Cohort,
    *,
    track: str,
    pop_size: int = 256,
    n_gens: int = 100,
    max_gens: int = 150,
    n_seeds: int = 3,
    d_lo: float = 0.5,
    d_hi: float = 8.0,
    base_seed: int = 20261221,
    warm_specs: list[ScheduleSpec] | None = None,
) -> dict[str, Any]:
    """Run warm-started multi-seed Track A or Track B NSGA-III + 4D MAP-Elites."""
    assert track in ("A", "B")
    dev = next(iter(cohort.s_bins.values())).device
    s_std = _eval_s_std_baseline(cohort, dev)
    refs = das_dennis_directions(4, 5)
    me_archive: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    gens_run_per_seed: list[int] = []
    beta_s = cohort.kinetics.alpha_s / max(cohort.kinetics.rho_t_gy, 1e-12)

    def _eval_pop(cand: list[FreeFormGenome]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:  # noqa: E501
        d_t, t_t, dr_t, m_t = _pack_genomes(cand, dev)
        ev = evaluate_l2_batch(d_t, t_t, dr_t, m_t, cohort)
        tcp_np = ev.tcp_eot.detach().cpu().numpy()
        lns_np = ev.log10_n_surv.detach().cpu().numpy()
        ott_np = ev.ott_days.detach().cpu().numpy()
        imm_np = ev.immune_exposure.detach().cpu().numpy()
        mo_np = ev.max_oar_ntcp.detach().cpu().numpy()
        p50_np = ev.cohort_p50_max_oar_ntcp.detach().cpu().numpy()
        pctf_np = ev.pct_patients_oar_feasible.detach().cpu().numpy()
        pp_np = ev.p_plus_indep.detach().cpu().numpy()
        fe_np = ev.feasible_oar.detach().cpu().numpy()
        org_np = {k: v.detach().cpu().numpy() for k, v in ev.oar_ntcp_by_organ.items()}
        tcp_eff = tcp_np
        dk_np = np.zeros_like(tcp_np)
        pk_np = np.full_like(tcp_np, 0.15)
        pp_g2m_np = pp_np
        if track == "B":
            tcp_eff, dk_np, pk_np, _ = eval_g2m_anchored_batch(
                d_t.detach().cpu().numpy(), t_t.detach().cpu().numpy(),
                dr_t.detach().cpu().numpy(), m_t.detach().cpu().numpy(),
                tcp_np, alpha=cohort.kinetics.alpha_s, beta=beta_s,
                t_k_h=cohort.kinetics.t_k_h, t_eff_h=cohort.kinetics.t_eff_h, b_arrest=1.8,
                log10_n_surv_base_np=lns_np,
            )
            # Compute consistent survival-weighted P+_G2M (never 0.0 when tcp_eff > 0).
            surv_ratio = np.where(tcp_np > 1e-12, pp_np / np.maximum(tcp_np, 1e-12), 1.0 - mo_np)
            pp_g2m_np = tcp_eff * np.clip(surv_ratio, 0.0, 1.0)
        objs = np.column_stack([-tcp_eff, mo_np, ott_np / 56.0, imm_np])
        cv = np.zeros(len(cand), dtype=np.float64)
        for sp in cohort.oar_specs:
            cv += np.maximum(org_np[sp.organ_id] - sp.tau, 0.0)
        if track == "B":
            min_gaps = np.array(
                [float(np.min(g.gaps_h)) if g.gaps_h.size > 0 else 24.0 for g in cand],
                dtype=np.float64,
            )
            cv += compute_track_b_violation(ott_np, min_gaps)
        return objs, cv, fe_np, {
            "tcp_base": tcp_np, "lns": lns_np, "tcp_eff": tcp_eff, "p_plus": pp_np,
            "p_plus_g2m": pp_g2m_np, "dk": dk_np, "pk_g2m": pk_np,
            "ott_days": ott_np, "imm": imm_np, "max_oar": mo_np,
            "p50_oar": p50_np, "pct_pat_feas": pctf_np, "org_np": org_np,
        }

    for sd_i in range(n_seeds):
        rng = np.random.default_rng(base_seed + sd_i * 97 + (0 if track == "A" else 1000))
        pop = _sample_initial_pop(rng, pop_size, d_lo, d_hi, warm_specs if sd_i == 0 else warm_specs[: max(1, pop_size // 4)] if warm_specs else None)  # noqa: E501
        best_seen, stale, gen_done = -1.0, 0, 0
        for gen in range(max_gens):
            combined = pop + _mutate_crossover(pop, rng, pop_size, d_lo, d_hi)
            objs, cv, feas, extra = _eval_pop(combined)
            sel = nsga3_select(objs, cv, refs, pop_size, rng)
            pop = [combined[i] for i in sel]
            imm_scale = max(float(np.percentile(extra["imm"], 95)), 1e-6)
            for i in sel:
                if not bool(feas[i]) or float(cv[i]) > 1e-12:
                    continue
                key = _archive_4d_key(combined[i], float(extra["ott_days"][i]), float(extra["imm"][i]), imm_scale)  # noqa: E501
                score = float(extra["p_plus"][i]) if track == "A" else float(extra["p_plus_g2m"][i])
                if key not in me_archive or score > me_archive[key]["score"]:
                    all_le_std = all(float(extra["org_np"][sp.organ_id][i]) <= s_std["oar_ntcp_by_organ"][sp.organ_id] + 1e-6 for sp in cohort.oar_specs)  # noqa: E501
                    min_gap = float(np.min(combined[i].gaps_h)) if combined[i].gaps_h.size > 0 else 24.0  # noqa: E501
                    pp_base = float(extra["p_plus"][i])
                    pp_eff = float(extra["p_plus_g2m"][i])
                    me_archive[key] = {
                        "score": score, "p_plus": pp_base if track == "A" else pp_eff,
                        "p_plus_track_a_base": pp_base, "p_plus_g2m": pp_eff,
                        "tcp_base": float(extra["tcp_base"][i]), "tcp_eff": float(extra["tcp_eff"][i]),  # noqa: E501
                        "log10_n_surv_base": float(extra["lns"][i]),
                        "delta_log_kill_vs_24h": round(float(extra["dk"][i]), 6),
                        "peak_g2m_fraction": round(float(extra["pk_g2m"][i]), 5),
                        "max_oar_ntcp": float(extra["max_oar"][i]),
                        "cohort_p50_max_oar_ntcp": float(extra["p50_oar"][i]),
                        "pct_patients_oar_feasible": round(float(extra["pct_pat_feas"][i]), 3),
                        "ott_days": float(extra["ott_days"][i]), "min_dark_gap_h": round(min_gap, 6),  # noqa: E501
                        "immune_exposure": float(extra["imm"][i]),
                        "strict_oar_le_std": bool(all_le_std),
                        "n_fx": int(combined[i].doses.size),
                        "total_dose_gy": round(float(np.sum(combined[i].doses)), 4),
                        "max_dose_gy": round(float(np.max(combined[i].doses)), 4),
                        "dose_rate_gy_h": float(combined[i].dose_rate),
                        "doses": [round(float(x), 6) for x in combined[i].doses],
                        "starts_h": [round(float(x), 6) for x in combined[i].starts_h()],
                    }
            cur_best = max((e["score"] for e in me_archive.values()), default=0.0)
            stale = stale + 1 if cur_best <= best_seen + 1e-5 else 0
            best_seen = max(best_seen, cur_best)
            gen_done = gen + 1
            if gen_done >= n_gens and stale >= 15:
                break
        gens_run_per_seed.append(gen_done)

    elites = list(me_archive.values())
    ch_max = max(elites, key=lambda e: e["p_plus"]) if elites else None
    oar_pool = [e for e in elites if e["strict_oar_le_std"]]
    ch_oar = max(oar_pool, key=lambda e: e["p_plus"]) if oar_pool else (min(elites, key=lambda e: (e["max_oar_ntcp"], -e["p_plus"])) if elites else None)  # noqa: E501
    imm_thr = min(4.0, s_std["immune_exposure"]) if cohort.site_id == "NSCLC" else s_std["immune_exposure"]  # noqa: E501
    imm_pool = [e for e in elites if e["immune_exposure"] < imm_thr - 1e-9] or [e for e in elites if e["immune_exposure"] <= s_std["immune_exposure"]]  # noqa: E501
    ch_imm = max(imm_pool, key=lambda e: e["p_plus"]) if imm_pool else (min(elites, key=lambda e: (e["immune_exposure"], -e["p_plus"])) if elites else None)  # noqa: E501

    track_b_xval: dict[str, Any] | None = None
    track_b_status = "OK" if track != "B" else "NO_FEASIBLE_TRACK_B_SCHEDULE"
    if track == "B":
        b_elig = [e for e in elites if e["ott_days"] >= 4.0 and e["min_dark_gap_h"] >= 4.0]
        if b_elig:
            ch_b = max(b_elig, key=lambda e: (e["p_plus_g2m"], e["tcp_eff"]))
            d_c = np.asarray(ch_b["doses"], dtype=np.float64)
            t_c = np.asarray(ch_b["starts_h"], dtype=np.float64)
            dr_c = np.full(d_c.size, ch_b["dose_rate_gy_h"], dtype=np.float64)
            m_c = np.ones(d_c.size, dtype=bool)
            tb_c = np.array([ch_b["tcp_base"]], dtype=np.float64)
            lns_c = np.array([ch_b["log10_n_surv_base"]], dtype=np.float64)
            track_b_xval = {"b_00_tcp": float(ch_b["tcp_base"])}
            for lbl, bv in (("b_08", 0.8), ("b_18", 1.8), ("b_35", 3.5)):
                t_g, dk, pk, tbr = eval_g2m_anchored_batch(
                    d_c[None, :], t_c[None, :], dr_c[None, :], m_c[None, :], tb_c,
                    alpha=cohort.kinetics.alpha_s, beta=beta_s,
                    t_k_h=cohort.kinetics.t_k_h, t_eff_h=cohort.kinetics.t_eff_h, b_arrest=bv,
                    log10_n_surv_base_np=lns_c,
                )
                track_b_xval[lbl] = {"tcp": float(t_g[0]), "delta_log_kill": float(dk[0]), "peak_g2m": float(pk[0])}  # noqa: E501
                track_b_xval["brenner_tcp"] = float(tbr[0])
            ch_max = ch_b
            track_b_status = "OK"
            b_oar_p = [e for e in b_elig if e["strict_oar_le_std"]]
            ch_oar = max(b_oar_p, key=lambda e: e["p_plus_g2m"]) if b_oar_p else min(b_elig, key=lambda e: (e["max_oar_ntcp"], -e["p_plus_g2m"]))  # noqa: E501
            b_imm_p = [e for e in b_elig if e["immune_exposure"] < imm_thr - 1e-9] or [e for e in b_elig if e["immune_exposure"] <= s_std["immune_exposure"]]  # noqa: E501
            ch_imm = max(b_imm_p, key=lambda e: e["p_plus_g2m"]) if b_imm_p else min(b_elig, key=lambda e: (e["immune_exposure"], -e["p_plus_g2m"]))  # noqa: E501
        else:
            ch_max = None
            ch_oar = None
            ch_imm = None
            track_b_status = "NO_FEASIBLE_TRACK_B_SCHEDULE"

    return {
        "config_id": cohort.config_id, "track": track, "status": track_b_status, "n_seeds": n_seeds,
        "gens_run_per_seed": gens_run_per_seed, "map_elites_cells": len(me_archive),
        "s_std_baseline": s_std, "champion_max_control": ch_max,
        "champion_oar_sparing": ch_oar, "champion_immune_sparing": ch_imm,
        "track_b_cross_eval": track_b_xval,
    }
