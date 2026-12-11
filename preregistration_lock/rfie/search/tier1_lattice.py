"""
RFIE Protocol v3.4.9a — Executable Tier 1 Restricted Finite Template Benchmark Enumerator
========================================================================================
Constructs, validates (OTT <= 56.0 d, max_i tau_i < dt_start, n in [3, 45]), canonicalizes
(strips 0-Gy rest days and time-shifts first active fraction to t_0 = 0.0 h), deduplicates
via canonical schedule identity, hashes deterministically with SHA-256, and emits an exact
reproducible lattice manifest hash.

All Tier 1 templates use fixed reference dose rate D_dot = 360.0 Gy/h (6.0 Gy/min).
"""
import hashlib
import itertools


def canonical_schedule_id(d_tuple, t_tuple, dose_rate=360.0):
    """Deterministic SHA-256 schedule ID for canonical (d_i, t_i, D_dot) schedule."""
    payload = (
        f"dr={dose_rate:.1f}|"
        + ",".join(f"{d:.4f}@{t:.4f}" for d, t in zip(d_tuple, t_tuple))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def enumerate_tier1_benchmark_set(dose_rate=360.0, max_ott_days=56.0, emit_sample_ids=10):
    """
    Enumerate 100% of schedules in the three Tier 1 restricted template families:
      - Family 1A-1 (Short-course fixed 24 h weekday start-to-start):
          n in {3, 4, 5}, d_i in {2, 4, 6, 8, 10, 12, 14, 16} Gy -> 37,376 raw.
      - Family 1A-2 (4-fraction variable start-to-start spacing):
          n = 4, d_i in {3, 5, 7, 9, 11, 13} Gy, dt_start in {24, 48, 72} h -> 34,992 raw.
      - Family 1B (Repeating 5-day Mon-Fri weekly template over W in {4, 5, 6, 7} weeks):
          daily levels in {0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0} Gy (excluding all-zero)
          -> 236,192 raw.
    Deduplication: Active fractions are extracted (d_i > 0) and time-shifted so t_0 = 0.0 h;
    identical (d_canon, t_canon, dose_rate) tuples (e.g., [2,0,0,0,0] vs [0,2,0,0,0] repeated
    over 4 weeks) collapse deterministically into one unique canonical schedule.
    """
    seen = set()
    raw_counts = {"1A_1": 0, "1A_2": 0, "1B": 0}
    unique_counts = {"1A_1": 0, "1A_2": 0, "1B": 0}
    dup_counts = {"1A_1": 0, "1A_2": 0, "1B": 0}
    infeasible_ott = 0
    infeasible_n = 0
    infeasible_overlap = 0
    primary_unique = 0      # max(d_i) <= 8.0 Gy
    exploratory_unique = 0  # max(d_i) > 8.0 Gy
    sample_records = []

    def register(family, d_canon, t_canon):
        nonlocal infeasible_ott, infeasible_n, infeasible_overlap, primary_unique, exploratory_unique
        raw_counts[family] += 1
        n_act = len(d_canon)
        if not (3 <= n_act <= 45):
            infeasible_n += 1
            return
        # Check non-overlap (end-to-start gap >= 0)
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
            sample_records.append({
                "family": family,
                "domain": domain,
                "n_active": n_act,
                "ott_days": round(ott_days, 4),
                "schedule_id_sha256": canonical_schedule_id(d_canon, t_canon, dose_rate),
                "doses_Gy": list(d_canon[:6]),
                "t_starts_h": list(t_canon[:6]),
            })

    # Family 1A-1
    levels_1a1 = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
    for n in (3, 4, 5):
        t_tup = tuple(i * 24.0 for i in range(n))
        for d_tup in itertools.product(levels_1a1, repeat=n):
            register("1A_1", d_tup, t_tup)

    # Family 1A-2
    levels_1a2 = (3.0, 5.0, 7.0, 9.0, 11.0, 13.0)
    gaps_1a2 = (24.0, 48.0, 72.0)
    for g1, g2, g3 in itertools.product(gaps_1a2, repeat=3):
        t_tup = (0.0, g1, g1 + g2, g1 + g2 + g3)
        for d_tup in itertools.product(levels_1a2, repeat=4):
            register("1A_2", d_tup, t_tup)

    # Family 1B
    levels_1b = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
    for tmpl in itertools.product(levels_1b, repeat=5):
        if all(v == 0.0 for v in tmpl):
            continue
        for W in (4, 5, 6, 7):
            d_act = []
            t_act = []
            for w_idx in range(W):
                base_h = w_idx * 168.0
                for day_idx, dv in enumerate(tmpl):
                    if dv > 0.0:
                        d_act.append(dv)
                        t_act.append(base_h + day_idx * 24.0)
            t0_shift = t_act[0]
            register("1B", tuple(d_act), tuple(t - t0_shift for t in t_act))

    # Deterministic manifest hash over the sorted canonical unique schedule set
    h_all = hashlib.sha256()
    for d_c, t_c in sorted(seen):
        h_all.update((str(d_c) + "|" + str(t_c) + "\n").encode("utf-8"))
    manifest_sha256 = h_all.hexdigest()

    return {
        "benchmark_classification": "Restricted finite template benchmark set (exhaustively enumerated within defined template families)",
        "fixed_dose_rate_Gy_per_h": dose_rate,
        "max_ott_days": max_ott_days,
        "raw_generated_by_family": raw_counts,
        "raw_total": sum(raw_counts.values()),
        "infeasible_rejected": {"n_out_of_bounds": infeasible_n, "overlap": infeasible_overlap, "ott_gt_56d": infeasible_ott},
        "time_translation_duplicates_removed_by_family": dup_counts,
        "duplicates_removed_total": sum(dup_counts.values()),
        "unique_canonical_by_family": unique_counts,
        "unique_primary_le_8Gy": primary_unique,
        "unique_exploratory_gt_8Gy": exploratory_unique,
        "unique_combined_total": primary_unique + exploratory_unique,
        "canonical_set_sha256": manifest_sha256,
        "sample_schedule_records": sample_records,
    }
