"""Option B expanded 10-family clinical & modulated schedule taxonomy builder."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from rfie.config import REPO_ROOT


@dataclass(frozen=True)
class TaxonomySchedule:
    """One named schedule candidate inside the 10-family Option B benchmark."""

    family: str
    schedule_name: str
    pattern_desc: str
    doses: list[float]
    t_start_h: list[float]
    dose_rates: list[float]
    is_iso_bed: bool = False


def _weekday_schedule(
    pattern: list[float], n_weeks: int, *, limit_fx: int | None = None, dr: float = 60.0
) -> tuple[list[float], list[float], list[float]]:
    d: list[float] = []
    t: list[float] = []
    for w in range(n_weeks):
        for wd in range(5):
            if limit_fx is not None and len(d) >= limit_fx:
                break
            dv = float(pattern[wd])
            if dv > 0.0:
                d.append(dv)
                t.append(float((w * 7 + wd) * 24.0))
    return d, t, [dr] * len(d)


def _rescale_iso_tumor_bed(doses: list[float], target_bed: float, alpha_beta: float) -> list[float]:
    """Scale uniform-pattern dose vector by positive factor s so sum(s*d + (s*d)^2/ab) = target."""
    a = sum(x * x for x in doses) / max(alpha_beta, 1e-6)
    b = sum(doses)
    disc = max(b * b + 4.0 * a * target_bed, 0.0)
    s = (-b + math.sqrt(disc)) / max(2.0 * a, 1e-12)
    return [round(x * s, 4) for x in doses]


def _bid_schedule(
    d_am: float, d_pm: float, n_days: int, gap_h: float = 6.0, dr: float = 60.0
) -> tuple[list[float], list[float], list[float]]:
    d, t = [], []
    day = 0
    built = 0
    while built < n_days:
        if day % 7 < 5:
            t0 = float(day * 24.0)
            d.extend([d_am, d_pm])
            t.extend([t0, t0 + d_am / dr + gap_h])
            built += 1
        day += 1
    return d, t, [dr] * len(d)


def _qod_schedule(
    dose: float, n_fx: int, step_days: float = 2.0, dr: float = 60.0
) -> tuple[list[float], list[float], list[float]]:
    t = [float(i * step_days * 24.0) for i in range(n_fx)]
    return [dose] * n_fx, t, [dr] * n_fx


def _priming_boost_schedule(
    d_prime: float, d_boost: float, n_pairs: int, gap_h: float, dr: float = 60.0
) -> tuple[list[float], list[float], list[float]]:
    d: list[float] = []
    t: list[float] = []
    t_cur = 0.0
    for _ in range(n_pairs):
        t_prime = t_cur
        t_boost = t_prime + d_prime / dr + gap_h
        d.extend([d_prime, d_boost])
        t.extend([t_prime, t_boost])
        t_end = t_boost + d_boost / dr
        # Advance to the next weekday >= max(t_prime + 24h, t_end + 4h) with zero overlap.
        t_cur = max(t_prime + 24.0, t_end + 4.0)
        if int(t_cur // 24.0) % 7 >= 5:
            t_cur = float((int(t_cur // 24.0) + (7 - int(t_cur // 24.0) % 7)) * 24.0)
    return d, t, [dr] * len(d)


def _std_params(config_id: str) -> tuple[int, float, int, float]:
    """Return (n_fx, d_per_fx, n_weeks, alpha_beta_gy)."""
    if "HNSCC" in config_id:
        return 35, 2.0, 7, 10.0
    if "PROSTATE" in config_id:
        return 39, 2.0, 8, 1.8
    if "GBM" in config_id:
        return 30, 2.0, 6, 8.0
    return 30, 2.0, 6, 10.0


def _load_locked_champions(config_id: str) -> list[TaxonomySchedule]:
    p_lock = REPO_ROOT / "results" / "phase4" / "phase4a_locked_setA_candidates.json"
    if not p_lock.is_file():
        return []
    locked = json.loads(p_lock.read_text(encoding="utf-8"))
    key = "2B_NSCLC_Huang_CRT__Moderate_Sparing" if config_id == "2B_NSCLC_Huang_CRT" else config_id
    if key not in locked:
        return []
    cands = locked[key]["h1a_candidate_ids"]
    roles = [("h1b_champion", str(locked[key]["h1b_champion_id"]))]
    if len(cands) > 1:
        roles.append(("best_h1a", str(cands[1])))
    need = {sid for _, sid in roles}
    by_sid: dict[str, dict[str, list[float]]] = {}
    for rel in (
        "results/phase3/tier1_pareto_seeds.parquet",
        "results/phase3/tier2_nsga3_pareto_fronts.parquet",
    ):
        pp: Path = REPO_ROOT / rel
        if not pp.is_file():
            continue
        import pyarrow.parquet as pq

        tbl = pq.read_table(pp, columns=["schedule_id", "payload_json"])
        for sid, pl_s in zip(
            tbl.column("schedule_id").to_pylist(),
            tbl.column("payload_json").to_pylist(),
            strict=True,
        ):
            if sid in need and sid not in by_sid:
                by_sid[sid] = json.loads(str(pl_s))
    out: list[TaxonomySchedule] = []
    for r_name, sid in roles:
        if sid in by_sid:
            pl = by_sid[sid]
            out.append(TaxonomySchedule("Family 9 - Locked Tier 2", r_name, f"Locked {r_name}", pl["d"], pl["t"], pl["dr"]))  # noqa: E501
    return out


def build_10_family_taxonomy(config_id: str) -> list[TaxonomySchedule]:
    """Build Families 1-9 for one clinical configuration (Family 10 loaded from Phase 4B)."""
    n_std, d_std, n_wks, ab = _std_params(config_id)
    target_bed = n_std * (d_std + d_std * d_std / ab)
    out: list[TaxonomySchedule] = []

    # Family 1 — Standard Uniform Mon-Fri
    d1, t1, dr1 = _weekday_schedule([d_std] * 5, n_wks, limit_fx=n_std)
    out.append(TaxonomySchedule("Family 1 - Standard", "S_std", f"{n_std * d_std:.0f} Gy / {n_std} fx", d1, t1, dr1))  # noqa: E501

    # Family 2 — Published Clinical Altered Standards
    if "HNSCC" in config_id:
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "RTOG9003_Hyperfx", "81.6 Gy / 68 fx (1.2 Gy BID, 6h)", *_bid_schedule(1.2, 1.2, 34, 6.0)))  # noqa: E501
        d_cb, t_cb = [], []
        for day_i in range(40):
            if day_i % 7 < 5:
                d_cb.append(1.8)
                t_cb.append(float(day_i * 24.0))
                if day_i >= 24:
                    d_cb.append(1.5)
                    t_cb.append(float(day_i * 24.0 + 6.03))
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "RTOG9003_ConcBoost", "72 Gy / 42 fx (40 d)", d_cb, t_cb, [60.0] * len(d_cb)))  # noqa: E501
        t_dah = [float((i // 6) * 168 + (i % 6) * 24) for i in range(35)]
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "DAHANCA_6fx_wk", "70 Gy / 35 fx (6 fx/wk)", [2.0] * 35, t_dah, [60.0] * 35))  # noqa: E501
    elif "NSCLC" in config_id:
        d_ch, t_ch = [], []
        for day_i in range(12):
            for rep in range(3):
                d_ch.append(1.5)
                t_ch.append(float(day_i * 24.0 + rep * 6.03))
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "CHART_54Gy_36fx", "54 Gy / 36 fx (1.5 Gy TID, 12 d)", d_ch, t_ch, [60.0] * len(d_ch)))  # noqa: E501
        d_h, t_h, dr_h = _weekday_schedule([2.0] * 5, 8, limit_fx=37)
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "RTOG0617_74Gy_37fx", "74 Gy / 37 fx", d_h, t_h, dr_h))  # noqa: E501
        d_m, t_m, dr_m = _weekday_schedule([3.0] * 5, 4)
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "ModHypo_60Gy_20fx", "60 Gy / 20 fx (3.0 Gy/fx)", d_m, t_m, dr_m))  # noqa: E501
    elif "PROSTATE" in config_id:
        d_c, t_c, dr_c = _weekday_schedule([3.0] * 5, 4)
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "CHHiP_60Gy_20fx", "60 Gy / 20 fx (3.0 Gy/fx)", d_c, t_c, dr_c))  # noqa: E501
        t_hy = [float((i // 3) * 168 + [0, 48, 96][i % 3]) for i in range(7)]
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "HYPO_RT_PC_42.7Gy_7fx", "42.7 Gy / 7 fx (6.1 Gy MWF)", [6.1] * 7, t_hy, [60.0] * 7))  # noqa: E501
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "PACE_B_36.25Gy_5fx", "36.25 Gy / 5 fx (7.25 Gy QOD)", *_qod_schedule(7.25, 5, 2.0)))  # noqa: E501
    else:
        d_sc, t_sc, dr_sc = _weekday_schedule([2.67] * 5, 3)
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "ShortCourse_40Gy_15fx", "40.05 Gy / 15 fx (2.67 Gy/fx)", d_sc, t_sc, dr_sc))  # noqa: E501
        d_eh, t_eh, dr_eh = _weekday_schedule([3.0] * 5, 4)
        out.append(TaxonomySchedule("Family 2 - Clinical Altered", "EscModHypo_60Gy_20fx", "60 Gy / 20 fx (3.0 Gy/fx)", d_eh, t_eh, dr_eh))  # noqa: E501

    # Families 3, 4, 5 — Repeating Weekly Front-Loaded, Back-Loaded, Alternating High-Low
    pat_groups = [
        ("Family 3 - Front-Loaded", [("Front_42211", [4, 2, 2, 1, 1]), ("Front_32221", [3, 2, 2, 2, 1]), ("Front_52111", [5, 2, 1, 1, 1])], True),  # noqa: E501
        ("Family 4 - Back-Loaded", [("Back_11224", [1, 1, 2, 2, 4]), ("Back_12223", [1, 2, 2, 2, 3]), ("Back_11125", [1, 1, 1, 2, 5])], True),  # noqa: E501
        ("Family 5 - Alternating Hi-Lo", [("Alt_41410", [4, 1, 4, 1, 0]), ("Alt_31312", [3, 1, 3, 1, 2]), ("Alt_31310", [3, 1, 3, 1, 0])], False),  # noqa: E501
    ]
    for fam, items, do_iso in pat_groups:
        for nm, pat in items:
            dp, tp, drp = _weekday_schedule([float(x) for x in pat], n_wks, limit_fx=n_std if all(x > 0 for x in pat) else None)  # noqa: E501
            out.append(TaxonomySchedule(fam, f"{nm}_raw", f"{pat} x {n_wks}w (raw)", dp, tp, drp))
            if do_iso:
                di = _rescale_iso_tumor_bed(dp, target_bed, ab)
                out.append(TaxonomySchedule(fam, f"{nm}_isoBED", f"{pat} x {n_wks}w (iso-BED)", di, tp, drp, is_iso_bed=True))  # noqa: E501

    # Family 6 — Multi-Week Macro-Ramps & Split-Course
    d_esc: list[float] = []
    t_esc: list[float] = []
    dr_esc: list[float] = []
    d_tap: list[float] = []
    t_tap: list[float] = []
    dr_tap: list[float] = []
    d_late: list[float] = []
    t_late: list[float] = []
    dr_late: list[float] = []
    for w in range(n_wks):
        frac = w / max(n_wks - 1, 1)
        de, dtp = round(1.5 + 1.0 * frac, 3), round(2.5 - 1.0 * frac, 3)
        dl = 1.75 if w < n_wks - 2 else 2.5
        for wd in range(5):
            if len(d_esc) < n_std:
                tt = float((w * 7 + wd) * 24.0)
                d_esc.append(de)
                t_esc.append(tt)
                dr_esc.append(60.0)
                d_tap.append(dtp)
                t_tap.append(tt)
                dr_tap.append(60.0)
                d_late.append(dl)
                t_late.append(tt)
                dr_late.append(60.0)
    out.append(TaxonomySchedule("Family 6 - Macro-Ramps", "Weekly_Esc_1.5_to_2.5", "1.5->2.5 Gy/fx ramp", d_esc, t_esc, dr_esc))  # noqa: E501
    out.append(TaxonomySchedule("Family 6 - Macro-Ramps", "Weekly_Taper_2.5_to_1.5", "2.5->1.5 Gy/fx taper", d_tap, t_tap, dr_tap))  # noqa: E501
    out.append(TaxonomySchedule("Family 6 - Macro-Ramps", "Late_Conc_Ramp_1.75_to_2.5", "1.75->2.5 Gy final 2w", d_late, t_late, dr_late))  # noqa: E501
    t_sp = [tt + (168.0 if idx >= n_std // 2 else 0.0) for idx, tt in enumerate(t1)]
    out.append(TaxonomySchedule("Family 6 - Macro-Ramps", "SplitCourse_1wk_Break", "S_std + 1-wk mid break", list(d1), t_sp, list(dr1)))  # noqa: E501

    # Family 7 — Spaced Weekday / Alternate-Day Hypofractionation
    dmwf, tmwf, drmwf = _weekday_schedule([4.0, 0.0, 4.0, 0.0, 2.0], n_wks)
    out.append(TaxonomySchedule("Family 7 - Spaced Hypo", "MWF_40402", "[4,0,4,0,2] MWF", dmwf, tmwf, drmwf))  # noqa: E501
    out.append(TaxonomySchedule("Family 7 - Spaced Hypo", "QOD_10fx", "6.0 Gy x 10 QOD", *_qod_schedule(6.0, 10, 2.0)))  # noqa: E501
    out.append(TaxonomySchedule("Family 7 - Spaced Hypo", "BiWeekly_8fx", "6.5 Gy x 8 bi-weekly", *_qod_schedule(6.5, 8, 3.5)))  # noqa: E501
    out.append(TaxonomySchedule("Family 7 - Spaced Hypo", "Weekly_6fx", "7.0 Gy x 6 once-weekly", *_qod_schedule(7.0, 6, 7.0)))  # noqa: E501

    # Family 8 — Priming-Plus-Timed-Boost Synchronization Schedules
    n_pairs = 15 if "HNSCC" in config_id else 12
    d_prime = 1.5
    d_boost = round((n_std * d_std) / n_pairs - d_prime, 3)
    for gap_h in (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0):
        out.append(TaxonomySchedule(
            "Family 8 - Priming+Boost G2M",
            f"PrimeBoost_gap{int(gap_h)}h",
            f"{d_prime:.1f}+{d_boost:.2f} Gy x {n_pairs} (gap={int(gap_h)}h)",
            *_priming_boost_schedule(d_prime, d_boost, n_pairs, gap_h),
        ))

    # Family 9 — Locked Tier 2 Champions
    out.extend(_load_locked_champions(config_id))
    return out
