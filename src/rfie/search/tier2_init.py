"""Locked Tier 1 seed loader, canonical genome projection, and deterministic NSGA-III init."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from rfie.config import REPO_ROOT
from rfie.ledger.schedule_vault import canonical_schedule_id, canonicalize_schedule
from rfie.search.nsga3_utils import polynomial_mutate, sbx_pair

DEFAULT_TIER2_INIT_LOCK: Path = REPO_ROOT / "results" / "phase3" / "tier2_init_lock.json"
DOSE_RATES_GY_H: tuple[float, ...] = (60.0, 180.0, 360.0, 720.0, 1440.0)
_SITE_STD: dict[str, tuple[int, float]] = {
    "1A_HNSCC_Pure": (35, 2.0), "1B_HNSCC_Hybrid": (35, 2.0),
    "2A_NSCLC_Belderbos_RT": (30, 2.0), "2B_NSCLC_Huang_CRT": (30, 2.0),
    "3_PROSTATE": (39, 2.0), "4_GBM": (30, 2.0),
}


@dataclass(frozen=True)
class ScheduleGenome:
    """Canonical radiotherapy schedule genome with active fractions n in [3, 45]."""

    doses: np.ndarray      # [n] float64 Gy
    gaps_h: np.ndarray     # [n-1] float64 end-to-start dark gaps (h) >= 4.0
    dose_rates: np.ndarray  # [n] float64 Gy/h

    @property
    def n_active(self) -> int:
        return int(self.doses.shape[0])

    def to_start_times(self) -> np.ndarray:
        """Compute canonical t_start_h (t_0 = 0.0) preserving exact end-to-start gaps."""
        n = self.n_active
        t = np.zeros(n, dtype=np.float64)
        if n > 1:
            t[1:] = np.cumsum((self.doses[:-1] / self.dose_rates[:-1]) + self.gaps_h)
        return t

    def schedule_id(self) -> str:
        t = self.to_start_times()
        d_c, t_c, dr_c = canonicalize_schedule(
            self.doses.tolist(), t.tolist(), self.dose_rates.tolist()
        )
        return canonical_schedule_id(d_c, t_c, dr_c)


def load_tier2_init_lock(lock_path: Path | None = None) -> dict[str, Any]:
    """Load frozen Tier 2 initialization lock JSON."""
    lp = lock_path or DEFAULT_TIER2_INIT_LOCK
    if not lp.is_file():
        raise RuntimeError(f"Missing Tier 2 init lock: {lp}")
    return dict(json.loads(lp.read_text(encoding="utf-8")))


def load_verified_tier1_seeds(
    lock_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load tier1_pareto_seeds.parquet after strict SHA-256, size, row, and schema checks."""
    lock = load_tier2_init_lock(lock_path)
    p_path = REPO_ROOT / str(lock["seed_parquet_relpath"])
    if not p_path.is_file():
        raise RuntimeError(f"Missing Tier 1 seed Parquet: {p_path}")
    raw = p_path.read_bytes()
    actual_size = len(raw)
    if actual_size != int(lock["seed_size_bytes"]):
        raise RuntimeError(
            f"Seed Parquet size mismatch: {actual_size} != {lock['seed_size_bytes']}"
        )
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != str(lock["seed_sha256"]):
        raise RuntimeError(
            f"Seed Parquet SHA-256 mismatch: {actual_sha} != {lock['seed_sha256']}"
        )
    tbl = pq.read_table(p_path)
    if int(tbl.num_rows) != int(lock["seed_row_count"]):
        raise RuntimeError(f"Seed row_count mismatch: {tbl.num_rows} != {lock['seed_row_count']}")
    schema = [{"name": f.name, "type": str(f.type)} for f in tbl.schema]
    if schema != lock["seed_schema"]:
        raise RuntimeError(f"Seed schema mismatch: {schema} != {lock['seed_schema']}")

    cols = {name: tbl.column(name).to_pylist() for name in tbl.column_names}
    rows: list[dict[str, Any]] = []
    for i in range(int(tbl.num_rows)):
        payload = json.loads(str(cols["payload_json"][i]))
        rows.append({
            "schedule_id": str(cols["schedule_id"][i]),
            "site_config": str(cols["site_config"][i]),
            "domain": str(cols["domain"][i]),
            "n_active": int(cols["n_active"][i]),
            "ott_days": float(cols["ott_days"][i]),
            "max_dose_gy": float(cols["max_dose_gy"][i]),
            "tcp_eot": float(cols["tcp_eot"][i]),
            "log10_n_surv": float(cols["log10_n_surv"][i]),
            "p_plus_indep": float(cols["p_plus_indep"][i]),
            "max_oar_ntcp": float(cols["max_oar_ntcp"][i]),
            "feasible_frac_78": float(cols["feasible_frac_78"][i]),
            "d": [float(x) for x in payload["d"]],
            "t": [float(x) for x in payload["t"]],
            "dr": [float(x) for x in payload["dr"]],
        })
    return lock, rows


def genome_from_lists(
    d_list: list[float], t_list: list[float], dr_list: list[float]
) -> ScheduleGenome:
    """Convert canonical (d, t, dr) lists into a ScheduleGenome."""
    d = np.asarray(d_list, dtype=np.float64)
    t = np.asarray(t_list, dtype=np.float64)
    dr = np.asarray(dr_list, dtype=np.float64)
    taus = d / dr
    gaps = np.maximum(4.0, t[1:] - (t[:-1] + taus[:-1])) if d.size > 1 else np.empty(0)
    return ScheduleGenome(doses=d, gaps_h=gaps, dose_rates=dr)


def project_genome(
    d_arr: np.ndarray, gaps_arr: np.ndarray, dr_arr: np.ndarray, domain: str
) -> ScheduleGenome:
    """Project arbitrary arrays onto valid Tier 2 domain bounds (0.25 Gy grid, OTT<=56d)."""
    n = int(np.clip(d_arr.shape[0], 3, 45))
    d = np.asarray(d_arr[:n], dtype=np.float64)
    dr = np.asarray(dr_arr[:n], dtype=np.float64)
    gaps = np.asarray(gaps_arr[: max(0, n - 1)], dtype=np.float64)
    if gaps.shape[0] < n - 1:
        gaps = np.pad(gaps, (0, n - 1 - gaps.shape[0]), constant_values=24.0)

    max_d = 8.0 if domain == "primary_le_8Gy" else 18.0
    d = np.round(np.clip(d, 0.5, max_d) * 4.0) / 4.0
    if domain == "exploratory_gt_8Gy" and float(np.max(d)) <= 8.0:
        d[int(np.argmax(d))] = 8.25

    allowed_dr = np.asarray(DOSE_RATES_GY_H, dtype=np.float64)
    dr_idx = np.argmin(np.abs(dr[:, None] - allowed_dr[None, :]), axis=1)
    dr = allowed_dr[dr_idx]

    gaps = np.clip(gaps, 4.0, 240.0)
    taus = d / dr
    total_beam_h = float(np.sum(taus))
    total_gap_h = float(np.sum(gaps))
    min_ott_h, max_ott_h = 24.0, 56.0 * 24.0
    if total_beam_h + total_gap_h > max_ott_h:
        avail_gap = max(0.0, max_ott_h - total_beam_h - 1e-6)
        min_req = 4.0 * (n - 1)
        if avail_gap < min_req:
            n = max(3, int(avail_gap // 4.0) + 1)
            d, dr, gaps = d[:n], dr[:n], np.full(n - 1, 4.0, dtype=np.float64)
        else:
            excess = total_gap_h - min_req
            scale = (avail_gap - min_req) / max(excess, 1e-12)
            gaps = 4.0 + (gaps - 4.0) * scale
    elif total_beam_h + total_gap_h < min_ott_h and n > 1:
        need = min_ott_h - (total_beam_h + total_gap_h) + 0.1
        gaps[-1] += need
    return ScheduleGenome(doses=d, gaps_h=gaps, dose_rates=dr)


def standard_clinical_genome(config_id: str) -> ScheduleGenome:
    """Build clinical S_std Mon-Fri schedule for a config."""
    n_fx, d_fx = _SITE_STD[config_id]
    d = np.full(n_fx, d_fx, dtype=np.float64)
    dr = np.full(n_fx, 360.0, dtype=np.float64)
    tau = d_fx / 360.0
    gaps = np.array(
        [72.0 - tau if (i + 1) % 5 == 0 else 24.0 - tau for i in range(n_fx - 1)],
        dtype=np.float64,
    )
    return ScheduleGenome(doses=d, gaps_h=gaps, dose_rates=dr)


def _template_genome(kind: str, domain: str, rng: np.random.Generator) -> ScheduleGenome:
    max_d = 8.0 if domain == "primary_le_8Gy" else 18.0
    n = int(rng.integers(3, 12)) if domain == "exploratory_gt_8Gy" else int(rng.integers(5, 36))
    if kind == "front_loaded":
        d = np.linspace(max_d * 0.9, 1.5, n)
        gaps = np.full(n - 1, 24.0)
    elif kind == "back_loaded":
        d = np.linspace(1.5, max_d * 0.9, n)
        gaps = np.full(n - 1, 24.0)
    elif kind == "alternating":
        hi, lo = min(max_d, 6.0 if domain == "primary_le_8Gy" else 12.0), 1.5
        d = np.array([hi if i % 2 == 0 else lo for i in range(n)], dtype=np.float64)
        gaps = np.full(n - 1, 24.0)
    elif kind == "hyperfrac":
        n = int(rng.integers(20, 45))
        d = np.full(n, 1.25)
        gaps = np.array([6.0 if i % 2 == 0 else 18.0 for i in range(n - 1)], dtype=np.float64)
    elif kind == "hypofrac":
        n = int(rng.integers(3, 10))
        d = rng.uniform(5.0 if domain == "primary_le_8Gy" else 8.5, max_d, size=n)
        gaps = np.full(n - 1, 48.0)
    elif kind == "weekend_gap":
        d = rng.uniform(1.5, max_d * 0.7, size=n)
        gaps = np.array([72.0 if (i + 1) % 5 == 0 else 24.0 for i in range(n - 1)])
    else:
        d = rng.uniform(0.75, max_d, size=n)
        gaps = rng.uniform(4.0, 96.0, size=n - 1)
    dr_choices = np.asarray(DOSE_RATES_GY_H, dtype=np.float64)
    dr = rng.choice(dr_choices, size=n)
    return project_genome(d, gaps, dr, domain)


def init_nsga3_population(
    config_id: str,
    domain: str,
    seed: int,
    seeds_rows: list[dict[str, Any]],
    *,
    pop_size: int = 512,
    max_seeded: int = 256,
) -> list[ScheduleGenome]:
    """Deterministic NSGA-III population initializer matching tier2_init_lock.json."""
    filtered = sorted(
        (r for r in seeds_rows if r["site_config"] == config_id and r["domain"] == domain),
        key=lambda r: str(r["schedule_id"]),
    )
    rng = np.random.default_rng(seed)
    pop: list[ScheduleGenome] = []
    seen_ids: set[str] = set()

    if domain == "primary_le_8Gy":
        g_std = standard_clinical_genome(config_id)
        pop.append(g_std)
        seen_ids.add(g_std.schedule_id())

    if filtered:
        anchors = [
            max(filtered, key=lambda r: (r["p_plus_indep"], -r["log10_n_surv"], r["schedule_id"])),
            min(filtered, key=lambda r: (r["log10_n_surv"], r["schedule_id"])),
            min(filtered, key=lambda r: (r["ott_days"], r["schedule_id"])),
            min(filtered, key=lambda r: (r["max_oar_ntcp"], r["schedule_id"])),
        ]
        for r in anchors:
            if len(pop) >= pop_size:
                break
            if r["schedule_id"] not in seen_ids:
                pop.append(genome_from_lists(r["d"], r["t"], r["dr"]))
                seen_ids.add(str(r["schedule_id"]))

        n_seed_cap = min(pop_size, max_seeded + (1 if domain == "primary_le_8Gy" else 0))
        rem_pool = [r for r in filtered if r["schedule_id"] not in seen_ids]
        need_from_pool = max(0, min(len(rem_pool), n_seed_cap - len(pop)))
        if need_from_pool > 0:
            idxs = rng.choice(len(rem_pool), size=need_from_pool, replace=False)
            for idx in idxs:
                r = rem_pool[int(idx)]
                pop.append(genome_from_lists(r["d"], r["t"], r["dr"]))
                seen_ids.add(str(r["schedule_id"]))

    kinds = ("front_loaded", "back_loaded", "alternating", "hyperfrac", "hypofrac", "weekend_gap")
    k_i = 0
    while len(pop) < pop_size:
        kind = kinds[k_i % len(kinds)] if k_i < len(kinds) * 6 else "random"
        k_i += 1
        pop.append(_template_genome(kind, domain, rng))
    return pop


def crossover_and_mutate(
    p1: ScheduleGenome, p2: ScheduleGenome, domain: str, rng: np.random.Generator
) -> ScheduleGenome:
    """Canonical SBX (eta_c=15) + polynomial mutation (eta_m=20) + gap/dr/n_fx operators."""
    n = p1.n_active if rng.random() < 0.5 else p2.n_active
    max_d = 8.0 if domain == "primary_le_8Gy" else 18.0
    d1 = np.resize(p1.doses, n)
    d2 = np.resize(p2.doses, n)
    c1, c2 = sbx_pair(d1, d2, 0.5, max_d, rng, eta_c=15.0)
    d = polynomial_mutate(c1 if rng.random() < 0.5 else c2, 0.5, max_d, rng, p_mut=0.25, eta_m=20.0)

    g1 = np.resize(p1.gaps_h if p1.n_active > 1 else np.array([24.0]), max(1, n - 1))
    g2 = np.resize(p2.gaps_h if p2.n_active > 1 else np.array([24.0]), max(1, n - 1))
    if n > 1:
        gc1, gc2 = sbx_pair(g1[: n - 1], g2[: n - 1], 4.0, 240.0, rng, eta_c=15.0)
        gaps = polynomial_mutate(gc1 if rng.random() < 0.5 else gc2, 4.0, 240.0, rng, p_mut=0.20, eta_m=20.0)  # noqa: E501
    else:
        gaps = np.empty(0, dtype=np.float64)

    dr = np.resize(p1.dose_rates if rng.random() < 0.5 else p2.dose_rates, n)
    if rng.random() < 0.15:
        dr[int(rng.integers(0, n))] = float(rng.choice(DOSE_RATES_GY_H))
    if rng.random() < 0.2:
        delta_n = int(rng.choice([-2, -1, 1, 2]))
        new_n = int(np.clip(n + delta_n, 3, 45))
        if new_n > n:
            d = np.concatenate([d, rng.uniform(1.0, 4.0, size=new_n - n)])
            gaps = np.concatenate([gaps, np.full(new_n - n, 24.0)])
            dr = np.concatenate([dr, np.full(new_n - n, float(dr[-1]))])
        elif new_n < n:
            d, gaps, dr = d[:new_n], gaps[: new_n - 1], dr[:new_n]
    return project_genome(d, gaps, dr, domain)


def pack_genomes_padded(
    genomes: list[ScheduleGenome], max_n: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ScheduleGenomes into [B, M] float64 arrays + boolean mask."""
    b = len(genomes)
    m_n = max_n if max_n is not None else max((g.n_active for g in genomes), default=1)
    d_pad = np.zeros((b, m_n), dtype=np.float64)
    t_pad = np.zeros((b, m_n), dtype=np.float64)
    dr_pad = np.full((b, m_n), 360.0, dtype=np.float64)
    m_pad = np.zeros((b, m_n), dtype=bool)
    for i, g in enumerate(genomes):
        n = g.n_active
        d_pad[i, :n] = g.doses
        t_pad[i, :n] = g.to_start_times()
        dr_pad[i, :n] = g.dose_rates
        m_pad[i, :n] = True
    return d_pad, t_pad, dr_pad, m_pad
