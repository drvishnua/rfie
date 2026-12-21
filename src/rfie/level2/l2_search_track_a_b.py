"""Level 2 Module 4: Track A (Immune/EDIC-aware) & Track B (G2/M) NSGA-III + 4D MAP-Elites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rfie.level2.l2_cohorts import L2Cohort
from rfie.level2.l2_physics_core import eval_g2m_anchored_batch, evaluate_l2_batch
from rfie.search.nsga3_utils import das_dennis_directions, nsga3_select

_DOSE_RATES: tuple[float, ...] = (60.0, 360.0, 1440.0)


@dataclass
class FreeFormGenome:
    """Full-variable genome: per-fx dose, active count, dark gaps >=4 h, active dose rate."""

    doses: np.ndarray       # [n] Gy
    gaps_h: np.ndarray      # [n-1] dark gap >= 4.0 h
    dose_rate: float        # Gy/h in {60, 360, 1440}

    def starts_h(self) -> np.ndarray:
        t = np.zeros(self.doses.size, dtype=np.float64)
        for i in range(1, self.doses.size):
            t[i] = t[i - 1] + self.doses[i - 1] / max(self.dose_rate, 1e-6) + self.gaps_h[i - 1]
        return t


def _clamp_genome(g: FreeFormGenome, d_lo: float, d_hi: float, max_ott_h: float = 56.0 * 24.0) -> FreeFormGenome:  # noqa: E501
    d = np.clip(g.doses, d_lo, d_hi)
    gaps = np.clip(g.gaps_h, 4.0, 168.0)
    ott = float(np.sum(gaps) + np.sum(d[:-1]) / max(g.dose_rate, 1e-6))
    if ott > max_ott_h and float(np.sum(gaps)) > 0.0:
        min_gaps = 4.0 * gaps.size
        avail = max(max_ott_h - np.sum(d[:-1]) / max(g.dose_rate, 1e-6) - min_gaps, 0.0)
        excess = np.maximum(gaps - 4.0, 0.0)
        if float(np.sum(excess)) > 0.0:
            gaps = 4.0 + excess * (avail / float(np.sum(excess)))
    return FreeFormGenome(d, gaps, g.dose_rate)


def _sample_initial_pop(rng: np.random.Generator, n_pop: int, d_lo: float, d_hi: float) -> list[FreeFormGenome]:  # noqa: E501
    pop: list[FreeFormGenome] = []
    for _ in range(n_pop):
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
        n_tgt = int(p1.doses.size if rng.random() < 0.7 else p2.doses.size)
        n_tgt = int(np.clip(n_tgt + int(rng.integers(-2, 3)), 5, 50))
        d1 = np.interp(np.linspace(0, 1, n_tgt), np.linspace(0, 1, p1.doses.size), p1.doses)
        d2 = np.interp(np.linspace(0, 1, n_tgt), np.linspace(0, 1, p2.doses.size), p2.doses)
        w = float(rng.random())
        d = w * d1 + (1.0 - w) * d2 + rng.normal(0.0, 0.35, size=n_tgt)
        g_src = p1.gaps_h if rng.random() < 0.5 else p2.gaps_h
        if g_src.size > 0:
            gaps = np.interp(np.linspace(0, 1, n_tgt - 1), np.linspace(0, 1, g_src.size), g_src)
        else:
            gaps = np.full(n_tgt - 1, 24.0)
        gaps = gaps + rng.normal(0.0, 4.0, size=n_tgt - 1)
        dr = float(rng.choice(_DOSE_RATES)) if rng.random() < 0.15 else p1.dose_rate
        off.append(_clamp_genome(FreeFormGenome(d, gaps, dr), d_lo, d_hi))
    return off


def _pack_genomes(pop: list[FreeFormGenome], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # noqa: E501
    b_sz = len(pop)
    max_n = max(g.doses.size for g in pop)
    d_np = np.zeros((b_sz, max_n), dtype=np.float64)
    t_np = np.zeros((b_sz, max_n), dtype=np.float64)
    dr_np = np.full((b_sz, max_n), 360.0, dtype=np.float64)
    m_np = np.zeros((b_sz, max_n), dtype=bool)
    for i, g in enumerate(pop):
        k = g.doses.size
        d_np[i, :k] = g.doses
        t_np[i, :k] = g.starts_h()
        dr_np[i, :k] = g.dose_rate
        m_np[i, :k] = True
    return (
        torch.tensor(d_np, dtype=torch.float64, device=dev),
        torch.tensor(t_np, dtype=torch.float64, device=dev),
        torch.tensor(dr_np, dtype=torch.float64, device=dev),
        torch.tensor(m_np, dtype=torch.bool, device=dev),
    )


def _archive_4d_key(g: FreeFormGenome, ott_days: float, imm_val: float, imm_max: float) -> tuple[int, int, int, int]:  # noqa: E501
    d = np.sort(np.maximum(g.doses, 0.0))
    n = d.size
    tot = max(float(np.sum(d)), 1e-12)
    gini = float((2.0 * np.sum(np.arange(1, n + 1) * d) / (n * tot)) - (n + 1.0) / n)
    t = g.starts_h()
    com = float(np.sum(t * g.doses) / tot) / max(float(t[-1]), 1.0) if n > 1 else 0.5
    b_g = int(np.clip(gini / 0.125, 0, 3))
    b_c = int(np.clip(com * 4.0, 0, 3))
    b_o = int(np.clip((ott_days / 56.0) * 4.0, 0, 3))
    b_i = int(np.clip((imm_val / max(imm_max, 1e-6)) * 4.0, 0, 3))
    return (b_g, b_c, b_o, b_i)


def run_l2_track_nsga3(
    cohort: L2Cohort,
    *,
    track: str,
    pop_size: int = 128,
    n_gens: int = 12,
    d_lo: float = 0.5,
    d_hi: float = 8.0,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Run Track A (immune-aware) or Track B (G2/M co-optimized) free-form NSGA-III + 4D ME."""
    assert track in ("A", "B")
    rng = np.random.default_rng(seed)
    dev = next(iter(cohort.s_bins.values())).device
    pop = _sample_initial_pop(rng, pop_size, d_lo, d_hi)
    n_obj = 3 + len(cohort.oar_specs)  # (1-TCP, OAR_1..K, OTT/56, Immune_Exposure)
    # Use 4-objective Das-Dennis projection for balanced speed & niching
    refs = das_dennis_directions(4, 5)
    me_archive: dict[tuple[int, int, int, int], dict[str, Any]] = {}

    def _eval_pop(cand: list[FreeFormGenome]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:  # noqa: E501
        d_t, t_t, dr_t, m_t = _pack_genomes(cand, dev)
        ev = evaluate_l2_batch(d_t, t_t, dr_t, m_t, cohort)
        tcp_np = ev.tcp_eot.detach().cpu().numpy()
        ott_np = ev.ott_days.detach().cpu().numpy()
        imm_np = ev.immune_exposure.detach().cpu().numpy()
        mo_np = ev.max_oar_ntcp.detach().cpu().numpy()
        pp_np = ev.p_plus_indep.detach().cpu().numpy()
        fe_np = ev.feasible_oar.detach().cpu().numpy()
        tcp_eff = tcp_np
        if track == "B":
            tcp_eff, dk, pk, tbr = eval_g2m_anchored_batch(
                d_t.detach().cpu().numpy(), t_t.detach().cpu().numpy(),
                dr_t.detach().cpu().numpy(), m_t.detach().cpu().numpy(),
                tcp_np, alpha=cohort.kinetics.alpha_s,
                beta=cohort.kinetics.alpha_s / max(cohort.kinetics.rho_t_gy, 1e-12),
                t_k_h=cohort.kinetics.t_k_h, t_eff_h=cohort.kinetics.t_eff_h, b_arrest=1.8,
            )
            extra = {"tcp_base": tcp_np, "delta_kill_g2m": dk, "peak_g2m": pk, "tcp_brenner": tbr}
        else:
            extra = {"tcp_base": tcp_np}
        # 4-objective vector: (-tcp_eff, max_oar_ntcp, ott_days/56, immune_exposure)
        objs = np.column_stack([-tcp_eff, mo_np, ott_np / 56.0, imm_np])
        cv = np.zeros(len(cand), dtype=np.float64)
        for sp in cohort.oar_specs:
            ov = ev.oar_ntcp_by_organ[sp.organ_id].detach().cpu().numpy()
            cv += np.maximum(ov - sp.tau, 0.0)
        extra.update({"p_plus": pp_np, "ott_days": ott_np, "imm": imm_np, "feas": fe_np, "max_oar": mo_np, "tcp_eff": tcp_eff})  # noqa: E501
        return objs, cv, fe_np, extra

    _ = n_obj
    for _gen in range(n_gens):
        off = _mutate_crossover(pop, rng, pop_size, d_lo, d_hi)
        combined = pop + off
        objs, cv, feas, extra = _eval_pop(combined)
        sel = nsga3_select(objs, cv, refs, pop_size, rng)
        pop = [combined[i] for i in sel]
        imm_scale = max(float(np.percentile(extra["imm"], 95)), 1e-6)
        for i in sel:
            if not bool(feas[i]):
                continue
            key = _archive_4d_key(combined[i], float(extra["ott_days"][i]), float(extra["imm"][i]), imm_scale)  # noqa: E501
            score = float(extra["p_plus"][i]) if track == "A" else float(extra["tcp_eff"][i]) * (1.0 - float(extra["max_oar"][i]))  # noqa: E501
            if key not in me_archive or score > me_archive[key]["score"]:
                me_archive[key] = {
                    "score": score, "p_plus": float(extra["p_plus"][i]),
                    "tcp_base": float(extra["tcp_base"][i]), "tcp_eff": float(extra["tcp_eff"][i]),
                    "max_oar_ntcp": float(extra["max_oar"][i]),
                    "ott_days": float(extra["ott_days"][i]),
                    "immune_exposure": float(extra["imm"][i]),
                    "n_fx": int(combined[i].doses.size),
                    "total_dose_gy": round(float(np.sum(combined[i].doses)), 4),
                    "max_dose_gy": round(float(np.max(combined[i].doses)), 4),
                    "dose_rate_gy_h": float(combined[i].dose_rate),
                    "doses": [round(float(x), 4) for x in combined[i].doses],
                    "starts_h": [round(float(x), 3) for x in combined[i].starts_h()],
                }

    # Final champion selection (Max-Control, OAR-Sparing, Immune-Sparing)
    elites = list(me_archive.values())
    ch_max = max(elites, key=lambda e: e["p_plus"]) if elites else None
    ch_oar = min(elites, key=lambda e: (e["max_oar_ntcp"], -e["p_plus"])) if elites else None
    ch_imm = min(elites, key=lambda e: (e["immune_exposure"], -e["p_plus"])) if elites else None

    # Cross-evaluate Track B champion under b=0, 0.8, 3.5 & Brenner
    track_b_xval: dict[str, Any] | None = None
    if track == "B" and ch_max is not None:
        d_c = np.asarray(ch_max["doses"], dtype=np.float64)
        t_c = np.asarray(ch_max["starts_h"], dtype=np.float64)
        dr_c = np.full(d_c.size, ch_max["dose_rate_gy_h"], dtype=np.float64)
        m_c = np.ones(d_c.size, dtype=bool)
        tb_c = np.array([ch_max["tcp_base"]], dtype=np.float64)
        track_b_xval = {}
        for lbl, b_val in (("cons_b08", 0.8), ("mod_b18", 1.8), ("ideal_b35", 3.5)):
            t_g, dk, pk, tbr = eval_g2m_anchored_batch(
                d_c[None, :], t_c[None, :], dr_c[None, :], m_c[None, :], tb_c,
                alpha=cohort.kinetics.alpha_s,
                beta=cohort.kinetics.alpha_s / max(cohort.kinetics.rho_t_gy, 1e-12),
                t_k_h=cohort.kinetics.t_k_h, t_eff_h=cohort.kinetics.t_eff_h, b_arrest=b_val,
            )
            track_b_xval[lbl] = {"tcp": float(t_g[0]), "delta_log_kill": float(dk[0]), "peak_g2m": float(pk[0])}  # noqa: E501
            track_b_xval["brenner_tcp"] = float(tbr[0])

    return {
        "config_id": cohort.config_id, "track": track, "map_elites_cells": len(me_archive),
        "champion_max_control": ch_max, "champion_oar_sparing": ch_oar,
        "champion_immune_sparing": ch_imm, "track_b_cross_eval": track_b_xval,
    }
