"""RFIE Protocol v3.4.9a — Executable Tier 1 Restricted Finite Template Benchmark Enumerator.

Constructs, validates (OTT <= 56.0 d, max_i tau_i < dt_start, n in [3, 45]), canonicalizes
(strips 0-Gy rest days and time-shifts first active fraction to t_0 = 0.0 h), deduplicates
via canonical schedule identity, hashes deterministically with SHA-256, and emits an exact
reproducible lattice manifest hash.

All Tier 1 templates use fixed reference dose rate D_dot = 360.0 Gy/h (6.0 Gy/min).
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FROZEN_TIER1_CANONICAL_SHA256 = (
    "272c3b719433e19ce6925e6f4591644f3c6b413778af419c921eba2cc3a538af"
)


@dataclass(frozen=True)
class Tier1ScheduleSet:
    """Exhaustive 282,320-schedule Tier 1 tensor bundle padded to [N, 45]."""

    d_padded: np.ndarray
    t_padded: np.ndarray
    dr_padded: np.ndarray
    mask: np.ndarray
    n_active: np.ndarray
    ott_days: np.ndarray
    max_dose_gy: np.ndarray
    is_primary: np.ndarray
    canonical_set_sha256: str
    raw_counts: dict[str, int]
    unique_counts: dict[str, int]
    dup_counts: dict[str, int]


def canonical_schedule_id(
    d_tuple: Sequence[float],
    t_tuple: Sequence[float],
    dose_rate: float = 360.0,
) -> str:
    """Return deterministic SHA-256 schedule ID for canonical (d_i, t_i, D_dot)."""
    payload = f"dr={dose_rate:.1f}|" + ",".join(
        f"{d:.4f}@{t:.4f}" for d, t in zip(d_tuple, t_tuple, strict=True)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def enumerate_tier1_benchmark_set(
    dose_rate: float = 360.0,
    max_ott_days: float = 56.0,
    emit_sample_ids: int = 10,
) -> dict[str, Any]:
    """Enumerate 100% of schedules across the three Tier 1 restricted template families.

    Families:
      - 1A-1: n in {3, 4, 5}, d_i in {2..16} Gy step 2, fixed 24 h spacing (37,376 raw).
      - 1A-2: n = 4, d_i in {3..13} Gy step 2, dt_start in {24, 48, 72} h (34,992 raw).
      - 1B: 5-day Mon-Fri weekly template over W in {4, 5, 6, 7} weeks (236,192 raw).
    """
    seen: set[tuple[tuple[float, ...], tuple[float, ...]]] = set()
    raw_counts: dict[str, int] = {"1A_1": 0, "1A_2": 0, "1B": 0}
    unique_counts: dict[str, int] = {"1A_1": 0, "1A_2": 0, "1B": 0}
    dup_counts: dict[str, int] = {"1A_1": 0, "1A_2": 0, "1B": 0}
    infeasible_ott = 0
    infeasible_n = 0
    infeasible_overlap = 0
    primary_unique = 0
    exploratory_unique = 0
    sample_records: list[dict[str, Any]] = []

    def register(
        family: str,
        d_canon: tuple[float, ...],
        t_canon: tuple[float, ...],
    ) -> None:
        nonlocal infeasible_ott, infeasible_n, infeasible_overlap
        nonlocal primary_unique, exploratory_unique
        raw_counts[family] += 1
        n_act = len(d_canon)
        if not (3 <= n_act <= 45):
            infeasible_n += 1
            return
        for idx in range(n_act - 1):
            if t_canon[idx] + d_canon[idx] / dose_rate > t_canon[idx + 1] + 1e-12:
                infeasible_overlap += 1
                return
        ott_days = (t_canon[-1] + d_canon[-1] / dose_rate - t_canon[0]) / 24.0
        if ott_days > max_ott_days + 1e-12:
            infeasible_ott += 1
            return
        key = (d_canon, t_canon)
        if key in seen:
            dup_counts[family] += 1
            return
        seen.add(key)
        unique_counts[family] += 1
        domain = "primary_le_8Gy" if max(d_canon) <= 8.0 else "exploratory_gt_8Gy"
        if domain == "primary_le_8Gy":
            primary_unique += 1
        else:
            exploratory_unique += 1
        if len(sample_records) < emit_sample_ids:
            sample_records.append(
                {
                    "family": family,
                    "domain": domain,
                    "n_active": n_act,
                    "ott_days": round(ott_days, 4),
                    "schedule_id_sha256": canonical_schedule_id(d_canon, t_canon, dose_rate),
                    "doses_Gy": list(d_canon[:6]),
                    "t_starts_h": list(t_canon[:6]),
                }
            )

    levels_1a1 = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
    for n in (3, 4, 5):
        t_tup = tuple(i * 24.0 for i in range(n))
        for d_tup in itertools.product(levels_1a1, repeat=n):
            register("1A_1", d_tup, t_tup)

    levels_1a2 = (3.0, 5.0, 7.0, 9.0, 11.0, 13.0)
    gaps_1a2 = (24.0, 48.0, 72.0)
    for g1, g2, g3 in itertools.product(gaps_1a2, repeat=3):
        t_tup4: tuple[float, ...] = (0.0, g1, g1 + g2, g1 + g2 + g3)
        for d_tup in itertools.product(levels_1a2, repeat=4):
            register("1A_2", d_tup, t_tup4)

    levels_1b = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
    for tmpl in itertools.product(levels_1b, repeat=5):
        if all(v == 0.0 for v in tmpl):
            continue
        for weeks in (4, 5, 6, 7):
            d_act: list[float] = []
            t_act: list[float] = []
            for w_idx in range(weeks):
                base_h = w_idx * 168.0
                for day_idx, dv in enumerate(tmpl):
                    if dv > 0.0:
                        d_act.append(dv)
                        t_act.append(base_h + day_idx * 24.0)
            t0_shift = t_act[0]
            register("1B", tuple(d_act), tuple(t - t0_shift for t in t_act))

    h_all = hashlib.sha256()
    for d_c, t_c in sorted(seen):
        h_all.update((str(d_c) + "|" + str(t_c) + "\n").encode("utf-8"))
    manifest_sha256 = h_all.hexdigest()

    return {
        "benchmark_classification": (
            "Restricted finite template benchmark set "
            "(exhaustively enumerated within defined template families)"
        ),
        "fixed_dose_rate_Gy_per_h": dose_rate,
        "max_ott_days": max_ott_days,
        "raw_generated_by_family": raw_counts,
        "raw_total": sum(raw_counts.values()),
        "infeasible_rejected": {
            "n_out_of_bounds": infeasible_n,
            "overlap": infeasible_overlap,
            "ott_gt_56d": infeasible_ott,
        },
        "time_translation_duplicates_removed_by_family": dup_counts,
        "duplicates_removed_total": sum(dup_counts.values()),
        "unique_canonical_by_family": unique_counts,
        "unique_primary_le_8Gy": primary_unique,
        "unique_exploratory_gt_8Gy": exploratory_unique,
        "unique_combined_total": primary_unique + exploratory_unique,
        "canonical_set_sha256": manifest_sha256,
        "sample_schedule_records": sample_records,
    }


def generate_tier1_schedule_tensors(
    dose_rate: float = 360.0,
    max_ott_days: float = 56.0,
) -> Tier1ScheduleSet:
    """Generate sorted 282,320 unique Tier 1 schedules as [N, 45] arrays and verify SHA-256."""
    seen: set[tuple[tuple[float, ...], tuple[float, ...]]] = set()
    raw_counts: dict[str, int] = {"1A_1": 0, "1A_2": 0, "1B": 0}
    unique_counts: dict[str, int] = {"1A_1": 0, "1A_2": 0, "1B": 0}
    dup_counts: dict[str, int] = {"1A_1": 0, "1A_2": 0, "1B": 0}

    def _reg(family: str, d_c: tuple[float, ...], t_c: tuple[float, ...]) -> None:
        raw_counts[family] += 1
        n_act = len(d_c)
        if not (3 <= n_act <= 45):
            return
        for idx in range(n_act - 1):
            if t_c[idx] + d_c[idx] / dose_rate > t_c[idx + 1] + 1e-12:
                return
        if (t_c[-1] + d_c[-1] / dose_rate - t_c[0]) / 24.0 > max_ott_days + 1e-12:
            return
        key = (d_c, t_c)
        if key in seen:
            dup_counts[family] += 1
            return
        seen.add(key)
        unique_counts[family] += 1

    levels_1a1 = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
    for n in (3, 4, 5):
        t_tup = tuple(i * 24.0 for i in range(n))
        for d_tup in itertools.product(levels_1a1, repeat=n):
            _reg("1A_1", d_tup, t_tup)

    levels_1a2 = (3.0, 5.0, 7.0, 9.0, 11.0, 13.0)
    for g1, g2, g3 in itertools.product((24.0, 48.0, 72.0), repeat=3):
        t_tup4: tuple[float, ...] = (0.0, g1, g1 + g2, g1 + g2 + g3)
        for d_tup in itertools.product(levels_1a2, repeat=4):
            _reg("1A_2", d_tup, t_tup4)

    levels_1b = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
    for tmpl in itertools.product(levels_1b, repeat=5):
        if all(v == 0.0 for v in tmpl):
            continue
        for weeks in (4, 5, 6, 7):
            d_act: list[float] = []
            t_act: list[float] = []
            for w_idx in range(weeks):
                base_h = w_idx * 168.0
                for day_idx, dv in enumerate(tmpl):
                    if dv > 0.0:
                        d_act.append(dv)
                        t_act.append(base_h + day_idx * 24.0)
            t0_shift = t_act[0]
            _reg("1B", tuple(d_act), tuple(t - t0_shift for t in t_act))

    ordered = sorted(seen)
    h_all = hashlib.sha256()
    n_tot = len(ordered)
    d_arr = np.zeros((n_tot, 45), dtype=np.float64)
    t_arr = np.zeros((n_tot, 45), dtype=np.float64)
    dr_arr = np.full((n_tot, 45), dose_rate, dtype=np.float64)
    m_arr = np.zeros((n_tot, 45), dtype=bool)
    n_act_arr = np.zeros((n_tot,), dtype=np.int32)
    ott_arr = np.zeros((n_tot,), dtype=np.float64)
    max_d_arr = np.zeros((n_tot,), dtype=np.float64)
    prim_arr = np.zeros((n_tot,), dtype=bool)

    for row_i, (d_c, t_c) in enumerate(ordered):
        h_all.update((str(d_c) + "|" + str(t_c) + "\n").encode("utf-8"))
        k = len(d_c)
        d_arr[row_i, :k] = d_c
        t_arr[row_i, :k] = t_c
        m_arr[row_i, :k] = True
        n_act_arr[row_i] = k
        ott_arr[row_i] = (t_c[-1] + d_c[-1] / dose_rate - t_c[0]) / 24.0
        md = max(d_c)
        max_d_arr[row_i] = md
        prim_arr[row_i] = md <= 8.0

    sha_val = h_all.hexdigest()
    if sha_val != FROZEN_TIER1_CANONICAL_SHA256:
        raise RuntimeError(
            f"Tier 1 SHA-256 mismatch: {sha_val} != {FROZEN_TIER1_CANONICAL_SHA256}"
        )
    return Tier1ScheduleSet(
        d_padded=d_arr, t_padded=t_arr, dr_padded=dr_arr, mask=m_arr,
        n_active=n_act_arr, ott_days=ott_arr, max_dose_gy=max_d_arr,
        is_primary=prim_arr, canonical_set_sha256=sha_val,
        raw_counts=raw_counts, unique_counts=unique_counts, dup_counts=dup_counts,
    )
