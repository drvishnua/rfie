"""Level 2 Module 3: 100% exhaustive, zero-omission full-variable schedule generator."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from rfie.level2.l2_cohorts import L2Cohort
from rfie.level2.l2_physics_core import evaluate_l2_batch

_STD_WEEKS: dict[str, int] = {
    "1A_HNSCC_Pure": 7, "1B_HNSCC_Hybrid": 7,
    "2A_NSCLC_Belderbos_RT": 6, "2B_NSCLC_Huang_CRT": 6,
    "3_PROSTATE": 8, "4_GBM": 6,
}


@dataclass(frozen=True)
class ScheduleSpec:
    """Deterministic active-fraction schedule specification."""

    block: str
    family: str
    name: str
    doses: tuple[float, ...]
    starts_h: tuple[float, ...]
    dose_rates_gy_h: tuple[float, ...]


def _gen_weekday_tuples(step: float, lo_sum: float, hi_sum: float, d_max: float = 8.0) -> list[tuple[float, ...]]:  # noqa: E501
    s_max = round(d_max / step)
    t_lo = round(lo_sum / step)
    t_hi = round(hi_sum / step)
    out: list[tuple[float, ...]] = []

    def _rec(rem: int, cur_s: int, buf: list[int]) -> None:
        if rem == 0:
            if t_lo <= cur_s <= t_hi:
                out.append(tuple(round(v * step, 4) for v in buf))
            return
        hi = min(s_max, t_hi - cur_s)
        lo = max(0, t_lo - cur_s - (rem - 1) * s_max)
        for v in range(lo, hi + 1):
            buf.append(v)
            _rec(rem - 1, cur_s + v, buf)
            buf.pop()

    _rec(5, 0, [])
    return out


def gen_int_10gy_weekday() -> list[tuple[float, ...]]:
    """Block A1: ALL 976 ordered integer 10 Gy/wk Mon-Fri tuples (28 multisets)."""
    return _gen_weekday_tuples(1.0, 10.0, 10.0, 8.0)


def gen_halfgy_10gy_weekday() -> list[tuple[float, ...]]:
    """Block A2: ALL 10,451 ordered 0.5 Gy-step 10.0 Gy/wk Mon-Fri tuples."""
    return _gen_weekday_tuples(0.5, 10.0, 10.0, 8.0)


def gen_int_6to15gy_weekday() -> list[tuple[float, ...]]:
    """Block A3: ALL 12,942 ordered integer 6-15 Gy/wk Mon-Fri tuples."""
    return _gen_weekday_tuples(1.0, 6.0, 15.0, 8.0)


def _repeat_weekday(pat: tuple[float, ...], weeks: int, dr: float = 360.0) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:  # noqa: E501
    d, t, drs = [], [], []
    for w in range(weeks):
        for wd, dv in enumerate(pat):
            if dv > 0.0:
                d.append(float(dv))
                t.append(float((w * 7 + wd) * 24.0))
                drs.append(dr)
    return tuple(d), tuple(t), tuple(drs)


def _build_spaced(n_fx: int, total_gy: float, gap_h: float, shape: str, dr: float = 360.0) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:  # noqa: E501
    if shape == "uniform":
        w = np.ones(n_fx)
    elif shape == "escalating":
        w = np.linspace(0.65, 1.35, n_fx)
    elif shape == "tapering":
        w = np.linspace(1.35, 0.65, n_fx)
    else:
        w = np.array([1.25 if i % 2 == 0 else 0.75 for i in range(n_fx)], dtype=float)
    d = tuple(round(float(x), 4) for x in (w / np.sum(w)) * total_gy)
    t = tuple(float(i * gap_h) for i in range(n_fx))
    return d, t, tuple(dr for _ in range(n_fx))


def _build_prime_boost(n_pairs: int, total_gy: float, gap_h: float, ratio: tuple[float, float], dr: float = 360.0) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:  # noqa: E501
    pair_gy = total_gy / n_pairs
    rsum = ratio[0] + ratio[1]
    d1, d2 = pair_gy * ratio[0] / rsum, pair_gy * ratio[1] / rsum
    d, t, drs = [], [], []
    t_cur = 0.0
    for _ in range(n_pairs):
        d.extend([round(d1, 4), round(d2, 4)])
        t.extend([round(t_cur, 4), round(t_cur + gap_h + d1 / dr, 4)])
        drs.extend([dr, dr])
        t_cur = max(t[-1] + d2 / dr + 4.0, t_cur + 24.0)
    return tuple(d), tuple(t), tuple(drs)


def _schedule_sha256(sc: ScheduleSpec) -> str:
    payload = "|".join([
        ",".join(f"{x:.4f}" for x in sc.doses),
        ",".join(f"{x:.3f}" for x in sc.starts_h),
        ",".join(f"{x:.1f}" for x in sc.dose_rates_gy_h),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_exhaustive_catalog(config_id: str, *, smoke: bool = False) -> list[ScheduleSpec]:
    """Build deterministic deduplicated Block A1/A2/A3 + Block B catalog for one config."""
    w_std = _STD_WEEKS[config_id]
    specs: list[ScheduleSpec] = []
    seen: set[str] = set()
    n_merged_by_rounding = 0

    def _add(sc: ScheduleSpec) -> None:
        nonlocal n_merged_by_rounding
        if not sc.doses or len(sc.doses) > 70:
            return
        sid = _schedule_sha256(sc)
        if sid not in seen:
            seen.add(sid)
            specs.append(sc)
        else:
            n_merged_by_rounding += 1

    wk_list: tuple[int, ...] = (w_std,) if smoke else (5, 6, 7, 8)
    if smoke:
        a1 = gen_int_10gy_weekday()[:25]
        a2 = gen_halfgy_10gy_weekday()[:20]
        a3 = gen_int_6to15gy_weekday()[:20]
    else:
        a1 = gen_int_10gy_weekday()
        a2 = gen_halfgy_10gy_weekday()
        a3 = gen_int_6to15gy_weekday()

    for wk in wk_list:
        for pat in a1:
            d, t, drs = _repeat_weekday(pat, wk)
            _add(ScheduleSpec("A1", f"A1_int10_{wk}w", f"A1_{wk}w_{''.join(str(int(x)) for x in pat)}", d, t, drs))  # noqa: E501
    for pat in a2:
        d, t, drs = _repeat_weekday(pat, w_std)
        _add(ScheduleSpec("A2", f"A2_half10_{w_std}w", f"A2_{w_std}w", d, t, drs))
    for pat in a3:
        d, t, drs = _repeat_weekday(pat, w_std)
        _add(ScheduleSpec("A3", f"A3_var6_15_{w_std}w", f"A3_{w_std}w", d, t, drs))

    # Block B: Clinical benchmarks + ramps/breaks + spaced hypo + BID/TID + active dose rates
    d_std_tot = float(w_std * 10.0)
    d, t, drs = _repeat_weekday((2.0, 2.0, 2.0, 2.0, 2.0), w_std)
    _add(ScheduleSpec("B", "B_Clinical_Std", "S_std", d, t, drs))
    if config_id.startswith("1"):
        _add(ScheduleSpec("B", "B_Clinical_Std", "RTOG9003_Hyperfx", tuple([1.2] * 68), tuple(i * 12.0 if i % 2 else (i // 2) * 24.0 for i in range(68)), tuple([360.0] * 68)))  # noqa: E501
        # True DAHANCA 6 fx/wk Mon-Sat (Overgaard, Lancet 2003): 66 Gy / 33 fx, 48h Sun gap.
        t_dah6 = tuple(float(((i // 6) * 7 + (i % 6)) * 24.0) for i in range(33))
        _add(ScheduleSpec("B", "B_Clinical_Std", "DAHANCA_6fx", tuple([2.0] * 33), t_dah6, tuple([360.0] * 33)))  # noqa: E501
        # Direct trial comparator DAHANCA 5 fx/week Mon-Fri: 66 Gy / 33 fx, 6.5 weeks.
        t_dah5 = tuple(float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(33))
        _add(ScheduleSpec("B", "B_Clinical_Std", "DAHANCA_5fx", tuple([2.0] * 33), t_dah5, tuple([360.0] * 33)))  # noqa: E501
    if config_id.startswith("3"):
        _add(ScheduleSpec("B", "B_Clinical_Std", "CHHiP_60Gy_20fx", *_repeat_weekday((3.0, 3.0, 3.0, 3.0, 3.0), 4)))  # noqa: E501
        _add(ScheduleSpec("B", "B_Clinical_Std", "HYPO_RT_PC_42.7Gy_7fx", *_build_spaced(7, 42.7, 56.0, "uniform")))  # noqa: E501
        _add(ScheduleSpec("B", "B_Clinical_Std", "PACE_B_36.25Gy_5fx", *_build_spaced(5, 36.25, 48.0, "uniform")))  # noqa: E501
    if config_id.startswith("2"):
        _add(ScheduleSpec("B", "B_Clinical_Std", "CHART_54Gy_36fx", tuple([1.5] * 36), tuple(i * 8.0 for i in range(36)), tuple([360.0] * 36)))  # noqa: E501
    if config_id == "4_GBM":
        _add(ScheduleSpec("B", "B_Clinical_Std", "ShortCourse_40Gy_15fx", *_repeat_weekday((2.67, 2.67, 2.67, 2.67, 2.67), 3)))  # noqa: E501

    # Multi-week ramps & split breaks
    n_base = w_std * 5
    for ramp_name, wvec in (
        ("Ramp_Esc", np.linspace(0.6, 1.4, n_base)),
        ("Ramp_Taper", np.linspace(1.4, 0.6, n_base)),
        ("Ramp_U", np.concatenate([np.linspace(1.3, 0.7, n_base // 2), np.linspace(0.7, 1.3, n_base - n_base // 2)])),  # noqa: E501
        ("Ramp_Bell", np.concatenate([np.linspace(0.7, 1.3, n_base // 2), np.linspace(1.3, 0.7, n_base - n_base // 2)])),  # noqa: E501
    ):
        d_r = tuple(round(float(x), 4) for x in (wvec / np.sum(wvec)) * d_std_tot)
        t_r = tuple(float(((i // 5) * 7 + (i % 5)) * 24.0) for i in range(n_base))
        _add(ScheduleSpec("B", "B_Ramps", ramp_name, d_r, t_r, tuple([360.0] * n_base)))
    for brk_d in (3, 5, 7, 10):
        t_b = tuple(float(((i // 5) * 7 + (i % 5) + (brk_d if i >= n_base // 2 else 0)) * 24.0) for i in range(n_base))  # noqa: E501
        _add(ScheduleSpec("B", "B_SplitBreak", f"SplitBreak_{brk_d}d", tuple([2.0] * n_base), t_b, tuple([360.0] * n_base)))  # noqa: E501

    # Spaced & ultra-hypo grid (primary <=8 Gy/fx + exploratory >8 Gy/fx)
    n_grid = (5, 7, 10, 20) if smoke else (5, 6, 7, 8, 10, 12, 15, 20, 25)
    gap_grid = (24.0, 48.0) if smoke else (24.0, 48.0, 56.0, 84.0, 168.0)
    sh_grid = ("uniform", "escalating") if smoke else ("uniform", "escalating", "tapering", "alternating")  # noqa: E501
    for nf in n_grid:
        for gh in gap_grid:
            for sh in sh_grid:
                tot_gy = min(d_std_tot, nf * 8.0) if nf >= 8 else nf * 7.5
                _add(ScheduleSpec("B", "B_SpacedHypo", f"Hypo_{nf}fx_{int(gh)}h_{sh}", *_build_spaced(nf, tot_gy, gh, sh)))  # noqa: E501
                if nf in (5, 6) and not smoke:
                    _add(ScheduleSpec("B", "B_SpacedHypo_Expl", f"ExplHypo_{nf}fx_{int(gh)}h_{sh}", *_build_spaced(nf, min(nf * 16.0, 72.0), gh, sh)))  # noqa: E501

    # Priming + timed boost grid
    gaps_pb = (4.0, 8.0, 12.0, 24.0) if smoke else (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0)
    ratios = ((1.0, 1.0), (1.0, 2.0)) if smoke else ((1.0, 1.0), (1.0, 1.5), (1.0, 2.0), (1.0, 2.5), (1.5, 1.0), (2.0, 1.0))  # noqa: E501
    for gh in gaps_pb:
        for rat in ratios:
            _add(ScheduleSpec("B", "B_PrimeBoost", f"PB_{int(gh)}h_{rat[0]}to{rat[1]}", *_build_prime_boost(12, min(d_std_tot, 64.0), gh, rat)))  # noqa: E501

    # Active dose-rate sweep {60, 360, 1440} Gy/h on key clinical + hypo + PB archetypes
    for dr in (60.0, 360.0, 1440.0):
        _add(ScheduleSpec("B", "B_DoseRate", f"DR_{int(dr)}_std", *_repeat_weekday((2.0, 2.0, 2.0, 2.0, 2.0), w_std, dr)))  # noqa: E501
        _add(ScheduleSpec("B", "B_DoseRate", f"DR_{int(dr)}_PB6h", *_build_prime_boost(12, 60.0, 6.0, (1.0, 2.0), dr)))  # noqa: E501
        _add(ScheduleSpec("B", "B_DoseRate", f"DR_{int(dr)}_Hypo7", *_build_spaced(7, 47.25, 96.0, "escalating", dr)))  # noqa: E501
    return specs


def evaluate_and_archive_catalog(
    cohort: L2Cohort,
    catalog: list[ScheduleSpec],
    out_parquet: Path,
    *,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Stream exhaustive catalog through GPU evaluator and archive 100% of rows to Parquet."""
    dev = next(iter(cohort.s_bins.values())).device
    rows: list[dict[str, Any]] = []
    n_tot = len(catalog)
    eff_bs = min(batch_size, 512) if cohort.config_id == "2B_NSCLC_Huang_CRT" else batch_size

    for i0 in range(0, n_tot, eff_bs):
        chunk = catalog[i0 : i0 + eff_bs]
        b_sz = len(chunk)
        max_n = max(len(sc.doses) for sc in chunk)
        d_np = np.zeros((b_sz, max_n), dtype=np.float64)
        t_np = np.zeros((b_sz, max_n), dtype=np.float64)
        dr_np = np.full((b_sz, max_n), 360.0, dtype=np.float64)
        m_np = np.zeros((b_sz, max_n), dtype=bool)
        for bi, sc in enumerate(chunk):
            k = len(sc.doses)
            d_np[bi, :k] = sc.doses
            t_np[bi, :k] = sc.starts_h
            dr_np[bi, :k] = sc.dose_rates_gy_h
            m_np[bi, :k] = True

        ev = evaluate_l2_batch(
            torch.tensor(d_np, dtype=torch.float64, device=dev),
            torch.tensor(t_np, dtype=torch.float64, device=dev),
            torch.tensor(dr_np, dtype=torch.float64, device=dev),
            torch.tensor(m_np, dtype=torch.bool, device=dev),
            cohort,
        )
        tcp_a = ev.tcp_eot.detach().cpu().numpy()
        lns_a = ev.log10_n_surv.detach().cpu().numpy()
        mo_a = ev.max_oar_ntcp.detach().cpu().numpy()
        pp_a = ev.p_plus_indep.detach().cpu().numpy()
        ott_a = ev.ott_days.detach().cpu().numpy()
        imm_a = ev.immune_exposure.detach().cpu().numpy()
        fe_a = ev.feasible_oar.detach().cpu().numpy()
        bi_a = ev.binding_oar_idx.detach().cpu().numpy()

        for bi, sc in enumerate(chunk):
            max_d = max(sc.doses)
            rows.append({
                "schedule_id": _schedule_sha256(sc),
                "config_id": cohort.config_id,
                "block": sc.block,
                "family": sc.family,
                "name": sc.name,
                "n_fx": len(sc.doses),
                "total_dose_gy": round(float(sum(sc.doses)), 4),
                "max_dose_gy": round(float(max_d), 4),
                "is_primary_le_8gy": max_d <= 8.0 + 1e-9,
                "dose_rate_gy_h": round(float(sc.dose_rates_gy_h[0]), 2),
                "ott_days": round(float(ott_a[bi]), 3),
                "tcp_eot": float(tcp_a[bi]),
                "log10_n_surv": float(lns_a[bi]),
                "max_oar_ntcp": float(mo_a[bi]),
                "p_plus_indep": float(pp_a[bi]),
                "immune_exposure": float(imm_a[bi]),
                "oar_feasible": bool(fe_a[bi]),
                "binding_oar": cohort.oar_specs[int(bi_a[bi])].organ_id,
                "doses_json": ",".join(f"{x:.3f}" for x in sc.doses),
                "starts_h_json": ",".join(f"{x:.2f}" for x in sc.starts_h),
            })

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_parquet, index=False)
    feas_df = df[df["oar_feasible"]]
    return {
        "config_id": cohort.config_id,
        "total_evaluated": len(df),
        "feasible_count": len(feas_df),
        "infeasible_count": len(df) - len(feas_df),
        "best_feasible_p_plus": float(feas_df["p_plus_indep"].max()) if len(feas_df) else 0.0,
        "parquet": str(out_parquet),
    }
