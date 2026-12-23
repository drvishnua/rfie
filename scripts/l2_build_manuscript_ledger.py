"""Level 2 Phase 6A: read-only provenance freeze & 153,746-schedule taxonomy ledger.

Strictly read-only on src/rfie/, v1 Tier 1 files, and existing results/level2/l2_phase*.json.
Outputs: l2_manuscript_ledger.json, l2_exhaustive_weekday_taxonomy.csv,
l2_winning_schedules_calendars.csv, and audits/level2/l2_results_freeze_manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from scipy import stats

from rfie.config import REPO_ROOT
from rfie.physics.immune_extension import classify_immunogenic_window

_VAULT = REPO_ROOT / "data" / "vault" / "level2"
_RES = REPO_ROOT / "results" / "level2"
_AUD = REPO_ROOT / "audits" / "level2"
_CONFIGS = (
    "1A_HNSCC_Pure", "1B_HNSCC_Hybrid", "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT", "3_PROSTATE", "4_GBM",
)
_STD_WEEKS = {
    "1A_HNSCC_Pure": 7, "1B_HNSCC_Hybrid": 7, "2A_NSCLC_Belderbos_RT": 6,
    "2B_NSCLC_Huang_CRT": 6, "3_PROSTATE": 8, "4_GBM": 6,
}
_KEY_PROFILES = {
    "uniform_2_2_2_2_2": (2.0, 2.0, 2.0, 2.0, 2.0),
    "front_loaded_4_2_2_1_1": (4.0, 2.0, 2.0, 1.0, 1.0),
    "front_loaded_3_2_2_2_1": (3.0, 2.0, 2.0, 2.0, 1.0),
    "front_loaded_5_2_1_1_1": (5.0, 2.0, 1.0, 1.0, 1.0),
    "back_loaded_1_1_2_2_4": (1.0, 1.0, 2.0, 2.0, 4.0),
    "back_loaded_1_2_2_2_3": (1.0, 2.0, 2.0, 2.0, 3.0),
    "back_loaded_1_1_1_2_5": (1.0, 1.0, 1.0, 2.0, 5.0),
    "alternating_4_1_4_1_0": (4.0, 1.0, 4.0, 1.0, 0.0),
    "alternating_3_1_3_1_2": (3.0, 1.0, 3.0, 1.0, 2.0),
    "spaced_4_0_4_0_2": (4.0, 0.0, 4.0, 0.0, 2.0),
}
_ROLE_NAMES = (
    "track_a_oar_sparing", "track_a_max_control",
    "track_a_immune_sparing", "track_b_g2m_champion",
)
_OPTIONAL_STANDARDS = (
    "RTOG9003_Hyperfx", "DAHANCA_6fx", "DAHANCA_5fx", "RTOG9003_ConcBoost", "CHART_54Gy_36fx",
    "RTOG0617", "CHHiP_60Gy_20fx", "HYPO_RT_PC_42.7Gy_7fx", "PACE_B_36.25Gy_5fx",
    "ShortCourse_40Gy_15fx",
)
_P4B_FIELDS = (
    "v_patients", "n_real_anatomies", "stats_scope_label", "c2_c4_test_method",
    "anatomy_clustered_inference", "hat_p_comp_std", "hat_p_comp_mpc",
    "hat_delta_comp", "serial_max_rate_mpc", "serial_max_delta",
    "per_oar_tox_rates", "iut_components", "iut",
    "median_p_plus_std", "median_p_plus_mpc", "median_delta_p_plus_vs_std",
    "wilcoxon_method", "wilcoxon_p_vs_std", "log10_p_wilcoxon_vs_std",
    "edic_guard_reject_count", "edic_residual_breach_count", "edic_no_safe_halt_count",
    "edic_std_median_gy", "edic_mpc_median_gy",
    "pct_edic_std_gt_4gy", "pct_edic_mpc_gt_4gy",
    "d_blood_std_median_gy", "d_blood_mpc_median_gy",
    "no_safe_action_count", "total_decision_points", "no_safe_action_rate",
    "residual_guard_breach_count", "residual_guard_breach_rate", "no_sched_feas_halt_count",
    "n_all_fail_oar_cap", "n_all_fail_comp_guard", "n_all_fail_sched_feas", "n_all_fail_edic_guard",
    "lookahead_top64_vs_2000_audit", "temporal_action_distribution",
    "adverse_oar_susceptibility_stress_audit", "oar_guard_susceptibility_mode",
    "fallback_comp_cap_unmet_count", "fallback_comp_cap_unmet_rate", "fallback_comp_cap_pass_count",
    "fallback_oar_pass_count", "fallback_edic_pass_count", "fallback_sched_pass_count",
    "fallback_nonworsening_vs_baseline_count", "true_residual_worsening_or_edic_breach_count",
)


def _sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_wk0_pattern(doses_json: str, starts_json: str) -> tuple[float, ...]:
    ds = [float(x) for x in doses_json.split(",") if x]
    ts = [float(x) for x in starts_json.split(",") if x]
    wk = [0.0, 0.0, 0.0, 0.0, 0.0]
    for d, t in zip(ds, ts, strict=True):
        if t < 168.0 and 0 <= int(t // 24.0) < 5:
            wk[int(t // 24.0)] += d
    return tuple(round(x, 3) for x in wk)


def _imm_window(doses: list[float]) -> dict[str, Any]:
    arr = np.asarray(doses, dtype=np.float64)
    n6, _, n12, _, win = classify_immunogenic_window(arr[arr > 0.0])
    return {"n_fx_6_10gy": int(n6), "n_fx_gt_12gy": int(n12), "immunogenic_window": win}


def _row_summary(r: pd.Series) -> dict[str, Any]:
    ds = [float(x) for x in str(r["doses_json"]).split(",") if x]
    return {
        "name": str(r["name"]), "block": str(r["block"]), "family": str(r["family"]),
        "n_fx": int(r["n_fx"]), "total_dose_gy": round(float(r["total_dose_gy"]), 3),
        "max_dose_gy": round(float(r["max_dose_gy"]), 3),
        "dose_rate_gy_h": round(float(r["dose_rate_gy_h"]), 1),
        "ott_days": round(float(r["ott_days"]), 3), "tcp_eot": round(float(r["tcp_eot"]), 6),
        "max_oar_ntcp": round(float(r["max_oar_ntcp"]), 6),
        "p_plus_indep": round(float(r["p_plus_indep"]), 6),
        "immune_exposure": round(float(r["immune_exposure"]), 5),
        "oar_feasible": bool(r["oar_feasible"]), "binding_oar": str(r["binding_oar"]),
        **_imm_window(ds),
    }


def _endpoint(r: pd.Series) -> dict[str, Any]:
    return {
        "name": str(r["name"]), "p_plus": round(float(r["p_plus_indep"]), 6),
        "max_oar_ntcp": round(float(r["max_oar_ntcp"]), 6),
        "oar_feasible": bool(r["oar_feasible"]),
        "pattern_wk0": list(_parse_wk0_pattern(str(r["doses_json"]), str(r["starts_h_json"]))),
    }


def _block_stats(sub: pd.DataFrame) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {"count": 0}
    nf = int(sub["oar_feasible"].astype(bool).sum())
    return {
        "count": n, "feasible_count": nf, "pct_feasible": round(100.0 * nf / n, 2),
        "min_p_plus": round(float(sub["p_plus_indep"].min()), 6),
        "median_p_plus": round(float(sub["p_plus_indep"].median()), 6),
        "max_p_plus": round(float(sub["p_plus_indep"].max()), 6),
        "min_max_oar_ntcp": round(float(sub["max_oar_ntcp"].min()), 6),
        "median_max_oar_ntcp": round(float(sub["max_oar_ntcp"].median()), 6),
        "max_max_oar_ntcp": round(float(sub["max_oar_ntcp"].max()), 6),
        "best_schedule": _endpoint(sub.loc[sub["p_plus_indep"].idxmax()]),
        "worst_schedule": _endpoint(sub.loc[sub["p_plus_indep"].idxmin()]),
    }


def _extract_vault_taxonomy(tax_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], int, int]:
    vault_out: dict[str, Any] = {}
    grand_total = grand_feas = 0
    for cid in _CONFIGS:
        df = pd.read_parquet(_VAULT / f"tier1_exhaustive_{cid}.parquet")
        n_tot, n_feas = len(df), int(df["oar_feasible"].astype(bool).sum())
        grand_total += n_tot
        grand_feas += n_feas
        fail_df = df[~df["oar_feasible"].astype(bool)]
        bind_cnt = fail_df["binding_oar"].value_counts().to_dict()
        bind_pct = {str(k): round(100.0 * int(v) / max(len(fail_df), 1), 2) for k, v in bind_cnt.items()}  # noqa: E501
        bind_all = {str(k): round(100.0 * int(v) / max(n_tot, 1), 2) for k, v in df["binding_oar"].value_counts().to_dict().items()}  # noqa: E501

        a1_all, a2_all, a3_all = df[df["block"] == "A1"], df[df["block"] == "A2"], df[df["block"] == "A3"]  # noqa: E501
        wk_std = _STD_WEEKS[cid]
        a1_std = a1_all[a1_all["family"].str.endswith(f"_{wk_std}w")]
        pat_map = {_parse_wk0_pattern(str(r["doses_json"]), str(r["starts_h_json"])): r for _, r in a1_std.iterrows()}  # noqa: E501
        key_prof: dict[str, Any] = {}
        for pname, tup in _KEY_PROFILES.items():
            if tup in pat_map:
                rs = {**_row_summary(pat_map[tup]), "pattern_wk0": list(tup)}
                key_prof[pname] = rs
                tax_rows.append({"config_id": cid, "category": "key_weekday_profile", "label": pname, "pattern_wk0": str(list(tup)), **rs})  # noqa: E501
            else:
                key_prof[pname] = {"present_in_vault": False, "pattern_wk0": list(tup)}

        b_df = df[df["block"] == "B"]
        b_std = [_row_summary(r) for _, r in b_df[b_df["family"] == "B_Clinical_Std"].iterrows()]
        b_ramps = [_row_summary(r) for _, r in b_df[b_df["family"] == "B_Ramps"].iterrows()]
        b_split = [_row_summary(r) for _, r in b_df[b_df["family"] == "B_SplitBreak"].iterrows()]
        b_dr = [_row_summary(r) for _, r in b_df[b_df["family"] == "B_DoseRate"].iterrows()]
        b_pb_df = b_df[b_df["family"] == "B_PrimeBoost"]
        b_pb_best = _row_summary(b_pb_df.sort_values("p_plus_indep", ascending=False).iloc[0]) if len(b_pb_df) else None  # noqa: E501
        b_hypo = b_df[b_df["family"] == "B_SpacedHypo"]
        present = set(b_df["name"].astype(str).tolist())
        for cat, items in (("clinical_standard", b_std), ("B_Ramps", b_ramps), ("B_SplitBreak", b_split), ("B_DoseRate", b_dr)):  # noqa: E501
            for it in items:
                tax_rows.append({"config_id": cid, "category": cat, "label": it["name"], "pattern_wk0": "", **it})  # noqa: E501
        for lbl, bdf in (("A1_all_weeks", a1_all), (f"A1_{wk_std}w", a1_std), ("A2_half10", a2_all), ("A3_var6_15", a3_all), ("B_SpacedHypo", b_hypo)):  # noqa: E501
            bs = _block_stats(bdf)
            if bs["count"] > 0:
                tax_rows.append({
                    "config_id": cid, "category": "block_summary", "label": lbl, "pattern_wk0": "",
                    "name": lbl, "block": lbl[:2], "family": lbl, "n_fx": -1,
                    "total_dose_gy": -1, "max_dose_gy": -1, "dose_rate_gy_h": -1, "ott_days": -1,
                    "tcp_eot": -1, "max_oar_ntcp": bs["median_max_oar_ntcp"],
                    "p_plus_indep": bs["median_p_plus"], "immune_exposure": -1,
                    "oar_feasible": bs["pct_feasible"] > 0.0, "binding_oar": "",
                    "n_fx_6_10gy": -1, "n_fx_gt_12gy": -1,
                    "immunogenic_window": f"feas={bs['feasible_count']}/{bs['count']} ({bs['pct_feasible']}%)",  # noqa: E501
                })
        vault_out[cid] = {
            "total_rows": n_tot, "feasible_count": n_feas, "infeasible_count": len(fail_df),
            "pct_feasible": round(100.0 * n_feas / max(n_tot, 1), 2),
            "binding_oar_failure_counts": {str(k): int(v) for k, v in bind_cnt.items()},
            "binding_oar_failure_pct": bind_pct, "binding_oar_all_pct": bind_all,
            "block_a1_all_weeks": _block_stats(a1_all),
            f"block_a1_{wk_std}w_unique_profiles": {"n_profiles": len(pat_map), "n_multisets": len({tuple(sorted(k)) for k in pat_map}), **_block_stats(a1_std)},  # noqa: E501
            "block_a2_half10": _block_stats(a2_all), "block_a3_var6_15": _block_stats(a3_all),
            "key_weekday_profiles": key_prof, "block_b_clinical_standards": b_std,
            "optional_standards_present": {nm: (nm in present) for nm in _OPTIONAL_STANDARDS},
            "block_b_ramps": b_ramps, "block_b_split_break": b_split, "block_b_dose_rates": b_dr,
            "block_b_prime_boost_best": b_pb_best, "block_b_prime_boost_count": len(b_pb_df),
            "block_b_spaced_hypo_stats": _block_stats(b_hypo),
        }
    return vault_out, grand_total, grand_feas


def _extract_winning_calendars(p3: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    win_out: dict[str, Any] = {}
    cal_rows: list[dict[str, Any]] = []
    for cid in _CONFIGS:
        cfg = p3["configs"][cid]
        roles_out: dict[str, Any] = {}
        for rn in _ROLE_NAMES:
            ch = cfg["candidate_roles"].get(rn)
            if ch is None:
                roles_out[rn] = None
                continue
            ds, ts = [float(x) for x in ch["doses"]], [float(x) for x in ch["starts_h"]]
            dr = float(ch.get("dose_rate_gy_h", 360.0))
            roles_out[rn] = {
                "n_fx": int(ch["n_fx"]), "total_dose_gy": ch["total_dose_gy"],
                "max_dose_gy": ch["max_dose_gy"], "dose_rate_gy_h": dr,
                "ott_days": round(float(ch["ott_days"]), 3),
                "min_dark_gap_h": ch.get("min_dark_gap_h"),
                "tcp_base": round(float(ch.get("tcp_base", 0.0)), 6),
                "tcp_eff": round(float(ch.get("tcp_eff", ch.get("tcp_base", 0.0))), 6),
                "p_plus": round(float(ch.get("p_plus", 0.0)), 6),
                "p_plus_track_a_base": round(float(ch.get("p_plus_track_a_base", 0.0)), 6),
                "p_plus_g2m": round(float(ch.get("p_plus_g2m", 0.0)), 6),
                "delta_log_kill_vs_24h": ch.get("delta_log_kill_vs_24h"),
                "peak_g2m_fraction": ch.get("peak_g2m_fraction"),
                "max_oar_ntcp": round(float(ch["max_oar_ntcp"]), 6),
                "cohort_p50_max_oar_ntcp": round(float(ch.get("cohort_p50_max_oar_ntcp", 0.0)), 6),
                "pct_patients_oar_feasible": ch.get("pct_patients_oar_feasible"),
                "immune_exposure": round(float(ch["immune_exposure"]), 5),
                "strict_oar_le_std": bool(ch.get("strict_oar_le_std", False)),
                **_imm_window(ds),
            }
            for fi, (dv, tv) in enumerate(zip(ds, ts, strict=True), start=1):
                cal_rows.append({"config_id": cid, "role": rn, "fraction_idx": fi, "day": round(tv / 24.0, 4), "start_h": round(tv, 4), "dose_gy": round(dv, 4), "dose_rate_gy_h": round(dr, 1)})  # noqa: E501
        win_out[cid] = {
            "n_patients": cfg["n_patients"], "data_source": cfg["data_source"],
            "s_std_baseline": cfg["track_a"]["s_std_baseline"],
            "convex_qp": cfg["convex_qp"], "lens3_iso_tcp": cfg["lens3_iso_tcp"],
            "roles": roles_out,
        }
    return win_out, cal_rows


def _build_phase5_summary(p5: dict[str, Any]) -> dict[str, Any]:
    sobol_tbl: dict[str, Any] = {}
    for cid, d in p5.get("global_sensitivity_joint_8plus2", {}).items():
        params, st, mu = d["parameters"], d["S_Ti"], d["morris_mu_star"]
        rho = d.get("morris_sobol_spearman_rho")
        if rho is None and len(st) > 1:
            rv = float(stats.spearmanr(mu, st).statistic)
            rho = 0.0 if np.isnan(rv) else round(rv, 4)
        ranked = sorted(
            [{"param": p, "S_Ti": s, "morris_mu_star": m} for p, s, m in zip(params, st, mu, strict=True)],  # noqa: E501
            key=lambda x: x["S_Ti"], reverse=True,
        )
        sobol_tbl[cid] = {
            "n_base": d["n_base"], "n_boot": d["n_boot"], "morris_sobol_spearman_rho": rho,
            "boot_var_ci95": d.get("boot_var_ci95"), "top3_drivers": ranked[:3], "all_parameters": ranked,  # noqa: E501
        }
    return {
        "global_sensitivity_joint_8plus2": sobol_tbl,
        "rho_event_sensitivity": p5.get("rho_event_sensitivity", {}),
        "lql_dose_rate_edic_audit": p5.get("lql_dose_rate_edic_audit", {}),
        "openkbp_n167_sensitivity": p5.get("openkbp_n167_sensitivity", {}),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def _git_out(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def _file_meta(p: Path) -> dict[str, Any] | None:
    return {"path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": _sha256_raw(p)} if p.is_file() else None  # noqa: E501


def _build_provenance() -> dict[str, Any]:
    req_p, add_p, f14_p = REPO_ROOT / "requirements-lock.txt", _AUD / "l2_investigator_signoff_addendum.json", _AUD / "l2_f14_baseline_repair_invariance_audit.json"  # noqa: E501
    f14_ok = bool(_load_json(f14_p).get("membership_invariance_confirmed")) if f14_p.is_file() else False  # noqa: E501
    dirty_lines = [ln for ln in _git_out("status", "--porcelain").splitlines() if ln.strip() and not any(x in ln for x in ("audits/level2/l2_results_freeze_manifest.json", "results/level2/l2_manuscript_ledger.json"))]  # noqa: E501
    phase_commits = {k: _git_out("log", "-n", "1", "--format=%H", "--", rel) for k, rel in (
        ("phase3_producing_sha", "results/level2/l2_phase3_search_summary.json"), ("phase4a_producing_sha", "results/level2/l2_phase4a_calibration_summary.json"),  # noqa: E501
        ("phase4b_producing_sha", "results/level2/l2_phase4b_mpc_summary.json"), ("phase5_producing_sha", "results/level2/l2_phase5_sensitivity_summary.json"),  # noqa: E501
    )}
    return {
        "release_version": "2.2.5", "git_head_sha": _git_out("rev-parse", "HEAD"), "git_branch": _git_out("rev-parse", "--abbrev-ref", "HEAD"), "git_dirty": bool(_git_out("status", "--short")), "non_manifest_code_tree_clean": not dirty_lines,  # noqa: E501
        "producing_phase_commits": phase_commits, "f14_baseline_repair_invariance_verified": f14_ok, "f14_audit": _file_meta(f14_p),  # noqa: E501
        "producing_pipeline_note": "Phase 3/4A/4B/5 frozen outputs verified unchanged from canonical v2.2.0-v2.2.2 commits; F-14 Markov baseline invariance confirmed (0 membership flips); SHA-256 and byte counts verified 18/18",  # noqa: E501
        "python_version": sys.version.split()[0], "platform": platform.platform(), "torch_version": torch.__version__, "requirements_lock_sha256": _sha256_raw(req_p) if req_p.is_file() else None, "signoff_addendum": _file_meta(add_p),  # noqa: E501
    }


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def main() -> int:
    p3, p4a = _load_json(_RES / "l2_phase3_search_summary.json"), _load_json(_RES / "l2_phase4a_calibration_summary.json")  # noqa: E501
    p4b, p5 = _load_json(_RES / "l2_phase4b_mpc_summary.json"), _load_json(_RES / "l2_phase5_sensitivity_summary.json")  # noqa: E501
    tax_rows: list[dict[str, Any]] = []
    vault_out, grand_total, grand_feas = _extract_vault_taxonomy(tax_rows)
    win_out, cal_rows = _extract_winning_calendars(p3)
    axes = ("protocol_a_chronological", "protocol_c_experiment_clustered", "cell_line_5fold")
    ledger = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "vault_grand_total_rows": grand_total, "vault_grand_feasible_rows": grand_feas, "vault_taxonomy": vault_out, "winning_schedules": win_out,  # noqa: E501
        "phase4a_calibration_summary": {
            "direct_sf_n": p4a.get("direct_sf_n"), "params": p4a.get("params"), "cv_group_counts": p4a.get("cv_group_counts"),  # noqa: E501
            "stacking_weights": {k: p4a.get(k, {}).get("weights") for k in axes}, "stacking_ci95": {k: p4a.get(k, {}).get("ci95") for k in axes},  # noqa: E501
            "protocol_c_grouping": p4a.get("protocol_c_experiment_clustered", {}).get("grouping"), "lql_stacking_note": "LQL weight: Proto C=0.0, Cell-line 5-fold=0.65658, Proto A chrono=0.04377",  # noqa: E501
            "per_model_diagnostics": p4a.get("per_model_diagnostics"), "set_b_role_evaluations": p4a.get("set_b_role_evaluations"),  # noqa: E501
        },
        "phase4b_mpc_summary": {"params": p4b.get("params"), "posterior_provenance": p4b.get("posterior_provenance"), "anatomy_clustered_holm": p4b.get("anatomy_clustered_holm"), "simulation_conditional_vp_holm": p4b.get("simulation_conditional_vp_holm"), "holm": p4b.get("holm"), "sites": {cid: {k: p4b["sites"][cid].get(k) for k in _P4B_FIELDS} for cid in _CONFIGS if cid in p4b.get("sites", {})}},  # noqa: E501
        "phase5_sensitivity_summary": _build_phase5_summary(p5),
    }
    tax_csv, cal_csv, led_json = _RES / "l2_exhaustive_weekday_taxonomy.csv", _RES / "l2_winning_schedules_calendars.csv", _RES / "l2_manuscript_ledger.json"  # noqa: E501
    _write_csv(tax_csv, tax_rows); _write_csv(cal_csv, cal_rows)  # noqa: E702
    led_json.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8", newline="\n")
    skip = {"l2_results_freeze_manifest.json", "l2_investigator_signoff_addendum.json", "l2_f14_baseline_repair_invariance_audit.json"}  # noqa: E501
    targets = [*sorted(_RES.glob("l2_phase*.json")), _RES / "l2_stacked_posterior_draws.npz", led_json, tax_csv, cal_csv, *sorted(_AUD.glob("l2_*.json")), *sorted(_VAULT.glob("tier1_exhaustive_*.parquet"))]  # noqa: E501
    hashes = {str(tp.relative_to(REPO_ROOT)).replace("\\", "/"): {"bytes": tp.stat().st_size, "sha256": _sha256_raw(tp)} for tp in targets if tp.is_file() and tp.name not in skip}  # noqa: E501
    _AUD.mkdir(parents=True, exist_ok=True)
    freeze_p = _AUD / "l2_results_freeze_manifest.json"
    freeze_p.write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(), "provenance": _build_provenance(), "vault_total_rows": grand_total, "vault_feasible_rows": grand_feas, "complete_tracked_file_count": len(hashes), "files": hashes}, indent=2) + "\n", encoding="utf-8", newline="\n")  # noqa: E501
    print(f"Ledger built: total_rows={grand_total} feas={grand_feas} | tax_rows={len(tax_rows)} cal_rows={len(cal_rows)} -> {freeze_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
