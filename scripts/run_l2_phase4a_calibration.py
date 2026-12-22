"""Level 2 Phase 4A: Full 4-model HMC calibration, Protocol A/C/cell-line CV & Set A/B eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from rfie.calibration.bayesian_models import (
    _MODELS,
    _cluster_bootstrap_stacking_cis,
    _eval_cluster_lpd,
    _run_cluster_hmc,
    optimize_stacking_weights,
)
from rfie.config import REPO_ROOT
from rfie.level2.l2_calibration_helpers import eval_set_b_role, stack_all_four_models
from rfie.level2.l2_cohorts import ALL_L2_CONFIGS

_IN_V2 = REPO_ROOT / "data" / "processed" / "level2" / "in_vitro_registry_v2.parquet"
_OUT_DIR = REPO_ROOT / "results" / "level2"


def _make_group_folds(
    groups: np.ndarray, n_folds: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = sorted(set(str(g) for g in groups))
    rng = np.random.default_rng(seed)
    order = np.asarray(uniq, dtype=object)
    rng.shuffle(order)
    buckets = [set(order[i::n_folds].tolist()) for i in range(n_folds)]
    g_str = np.asarray([str(g) for g in groups], dtype=object)
    return [
        (np.flatnonzero([g not in b for g in g_str]), np.flatnonzero([g in b for g in g_str]))
        for b in buckets
    ]


def _sha256_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_doi(raw: str) -> str:
    s = str(raw).strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)


def _build_paper_cluster_ids(
    dois: np.ndarray, exps: np.ndarray, pmid_to_doi: dict[str, str | None] | None = None
) -> np.ndarray:
    """Connected components over normalized (DOI/PMID, canonical_doi, lower_exp_key) (M-03)."""
    cw = pmid_to_doi or {}
    n = len(dois)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_doi: dict[str, int] = {}
    seen_exp: dict[str, int] = {}
    for i in range(n):
        d_s, e_s = _normalize_doi(str(dois[i])), str(exps[i]).strip().lower()
        toks = [d_s] if d_s and d_s != "nan" else []
        if d_s.startswith("pmid:") and (cd := cw.get(d_s.split(":", 1)[1].strip())):
            toks.append(cd)
        for tk in toks:
            if tk in seen_doi:
                _union(i, seen_doi[tk])
            else:
                seen_doi[tk] = i
        if e_s and e_s != "nan":
            if e_s in seen_exp:
                _union(i, seen_exp[e_s])
            else:
                seen_exp[e_s] = i
    return np.asarray([f"PC_{_find(i)}" for i in range(n)], dtype=object)


def _assert_zero_group_overlap(
    folds: list[tuple[np.ndarray, np.ndarray]], groups: np.ndarray, label: str
) -> None:
    for fi, (tr, va) in enumerate(folds):
        ov = set(groups[tr].tolist()) & set(groups[va].tolist())
        assert not ov, f"{label} fold {fi} group overlap: {len(ov)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reuse-posterior", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = _OUT_DIR / ("l2_stacked_posterior_draws_smoke.npz" if args.smoke else "l2_stacked_posterior_draws.npz")  # noqa: E501
    out_p = _OUT_DIR / ("l2_phase4a_smoke.json" if args.smoke else "l2_phase4a_calibration_summary.json")  # noqa: E501
    p3_p = _OUT_DIR / ("l2_phase3_smoke.json" if args.smoke else "l2_phase3_search_summary.json")

    if args.reuse_posterior:
        src_npz = _OUT_DIR / "l2_stacked_posterior_draws.npz"
        if not src_npz.is_file():
            raise FileNotFoundError(f"--reuse-posterior requested but missing {src_npz}")
        data_npz = np.load(src_npz, allow_pickle=False)
        st_b = np.asarray(data_npz["set_b"], dtype=np.float64)
        prev = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {}
        prev_sha = prev.get("stacked_posterior_sha256")
        cur_sha = _sha256_raw(src_npz)
        if prev_sha and not args.smoke and prev_sha != cur_sha:
            raise RuntimeError(f"Posterior SHA-256 mismatch: {cur_sha} != {prev_sha}")
        set_b_eval: dict[str, Any] = {}
        if p3_p.is_file():
            p3 = json.loads(p3_p.read_text(encoding="utf-8"))
            for cid in ALL_L2_CONFIGS:
                if cid not in p3["configs"]:
                    continue
                roles = p3["configs"][cid].get("candidate_roles", {})
                c_eval: dict[str, Any] = {}
                for r_i, (rname, champ) in enumerate(roles.items()):
                    if champ is not None:
                        c_eval[rname] = eval_set_b_role(cid, champ, st_b, dev, n_draws=32 if args.smoke else int(st_b.shape[0]), seed=7000 + r_i)  # noqa: E501
                set_b_eval[cid] = c_eval
        peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
        out = dict(prev) if prev else {}
        out.update({
            "smoke": bool(args.smoke),
            "reused_posterior": True,
            "stacked_posterior_npz": str(src_npz.relative_to(REPO_ROOT)),
            "stacked_posterior_sha256": cur_sha,
            "set_b_role_evaluations": set_b_eval,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_vram_gb": round(peak_vram, 4),
        })
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"L2 Phase 4A (--reuse-posterior) done in {out['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
        return 0

    df = pd.read_parquet(_IN_V2)
    direct = df[df["strict_photon_confirmed"].astype(bool) & df["surviving_fraction"].notna()].copy()  # noqa: E501
    direct = direct[direct["dose_gy"].notna() & (direct["surviving_fraction"] > 0.0)].reset_index(drop=True)  # noqa: E501
    d_all = direct["dose_gy"].to_numpy(dtype=np.float64)
    y_all = -np.log(np.clip(direct["surviving_fraction"].to_numpy(dtype=np.float64), 1e-12, 1.0))
    _, c_all = np.unique(direct["experiment_identity_key"].astype(str).to_numpy(), return_inverse=True)  # noqa: E501

    tr_a = np.flatnonzero(direct["protocol_a_chrono_split"] == "TRAIN")
    va_a = np.flatnonzero(direct["protocol_a_chrono_split"] == "TEST")
    doi_arr = direct["source_doi_or_id"].astype(str).to_numpy()
    exp_arr = direct["experiment_identity_key"].astype(str).to_numpy()
    cl_arr = direct["cell_line_or_cohort"].astype(str).to_numpy()
    cw_p = REPO_ROOT / "manifests" / "level2" / "l2_pmid_doi_canonical_crosswalk.json"
    pmid_cw = json.loads(cw_p.read_text(encoding="utf-8")).get("pmid_to_doi", {}) if cw_p.is_file() else {}  # noqa: E501
    paper_grp = _build_paper_cluster_ids(doi_arr, exp_arr, pmid_cw)
    assert not (set(doi_arr[tr_a]) & set(doi_arr[va_a])), "Protocol A DOI overlap!"
    assert not (set(exp_arr[tr_a]) & set(exp_arr[va_a])), "Protocol A experiment overlap!"
    n_folds = 2 if args.smoke else 5
    folds_c = _make_group_folds(paper_grp, n_folds=n_folds, seed=2026)
    folds_cl = _make_group_folds(cl_arr, n_folds=n_folds, seed=2027)
    _assert_zero_group_overlap(folds_c, paper_grp, "protocol_c_paper_clustered")
    _assert_zero_group_overlap(folds_c, doi_arr, "protocol_c_doi")
    _assert_zero_group_overlap(folds_c, exp_arr, "protocol_c_exp")
    _assert_zero_group_overlap(folds_cl, cl_arr, "cell_line_5fold")
    group_counts = {
        "n_unique_papers": len(set(paper_grp.tolist())),
        "n_unique_dois": len(set(doi_arr.tolist())),
        "n_unique_experiments": len(set(exp_arr.tolist())),
        "n_unique_cell_lines": len(set(cl_arr.tolist())),
    }

    cv_ch, cv_warm, cv_draws, cv_leap = (2, 16, 24, 3) if args.smoke else (4, 200, 400, 8)
    fn_ch, fn_warm, fn_draws, fn_leap = (2, 20, 32, 4) if args.smoke else (4, 300, 2400, 10)
    n_boot = 200 if args.smoke else 2000

    elpd_a, elpd_c, elpd_cl = {}, {}, {}
    lpd_a_cols, lpd_c_cols, lpd_cl_cols = [], [], []
    for m in _MODELS:
        da, _ = _run_cluster_hmc(m, d_all[tr_a], y_all[tr_a], c_all[tr_a], seed=4201, n_draws=cv_draws, n_chains=cv_ch, warmup=cv_warm, n_leapfrog=cv_leap)  # noqa: E501
        la = _eval_cluster_lpd(m, da, d_all[va_a], y_all[va_a], c_all[va_a])
        elpd_a[m] = round(float(np.mean(la)), 4)
        lpd_a_cols.append(la)

        lc = np.concatenate([
            _eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=4201, n_draws=cv_draws, n_chains=cv_ch, warmup=cv_warm, n_leapfrog=cv_leap)[0], d_all[va], y_all[va], c_all[va])  # noqa: E501
            for tr, va in folds_c
        ])
        elpd_c[m] = round(float(np.mean(lc)), 4)
        lpd_c_cols.append(lc)

        lcl = np.concatenate([
            _eval_cluster_lpd(m, _run_cluster_hmc(m, d_all[tr], y_all[tr], c_all[tr], seed=4201, n_draws=cv_draws, n_chains=cv_ch, warmup=cv_warm, n_leapfrog=cv_leap)[0], d_all[va], y_all[va], c_all[va])  # noqa: E501
            for tr, va in folds_cl
        ])
        elpd_cl[m] = round(float(np.mean(lcl)), 4)
        lpd_cl_cols.append(lcl)

    mat_a, mat_c, mat_cl = np.stack(lpd_a_cols, 1), np.stack(lpd_c_cols, 1), np.stack(lpd_cl_cols, 1)  # noqa: E501
    w_a, w_c, w_cl = optimize_stacking_weights(mat_a), optimize_stacking_weights(mat_c), optimize_stacking_weights(mat_cl)  # noqa: E501
    ci_a = _cluster_bootstrap_stacking_cis(mat_a, n_boot=n_boot, seed=41)
    ci_c = _cluster_bootstrap_stacking_cis(mat_c, n_boot=n_boot, seed=42)
    ci_cl = _cluster_bootstrap_stacking_cis(mat_cl, n_boot=n_boot, seed=43)

    # Full 4-model final posterior (Set A & Set B independent MCMC chains)
    draws_a_by_m: dict[str, np.ndarray] = {}
    draws_b_by_m: dict[str, np.ndarray] = {}
    per_model_diag: dict[str, dict[str, Any]] = {}
    for idx_m, m in enumerate(_MODELS):
        da_m, dga = _run_cluster_hmc(m, d_all, y_all, c_all, seed=5100 + idx_m, n_draws=fn_draws, n_chains=fn_ch, warmup=fn_warm, n_leapfrog=fn_leap)  # noqa: E501
        db_m, dgb = _run_cluster_hmc(m, d_all, y_all, c_all, seed=6100 + idx_m, n_draws=fn_draws, n_chains=fn_ch, warmup=fn_warm, n_leapfrog=fn_leap)  # noqa: E501
        draws_a_by_m[m], draws_b_by_m[m] = da_m, db_m
        per_model_diag[m] = {
            "set_a_rhat": round(float(dga.get("split_rhat_max", 0.0)), 4),
            "set_a_ess": round(float(dga.get("ess_min", 0.0)), 1),
            "set_a_div": int(dga.get("n_divergences", 0)),
            "set_b_rhat": round(float(dgb.get("split_rhat_max", 0.0)), 4),
            "set_b_ess": round(float(dgb.get("ess_min", 0.0)), 1),
            "set_b_div": int(dgb.get("n_divergences", 0)),
        }

    st_a, st_b, cnt_a, cnt_b = stack_all_four_models(_MODELS, draws_a_by_m, draws_b_by_m, w_c, fn_draws, seed=2026)  # noqa: E501
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_p, set_a=st_a, set_b=st_b,
        stacking_weights_proto_c=w_c, stacking_weights_proto_a=w_a, stacking_weights_cell_line=w_cl,
        model_names=np.asarray(_MODELS),
    )

    set_b_eval_full: dict[str, Any] = {}
    if p3_p.is_file():
        p3 = json.loads(p3_p.read_text(encoding="utf-8"))
        for cid in ALL_L2_CONFIGS:
            if cid not in p3["configs"]:
                continue
            roles = p3["configs"][cid].get("candidate_roles", {})
            c_eval = {}
            for r_i, (rname, champ) in enumerate(roles.items()):
                if champ is not None:
                    c_eval[rname] = eval_set_b_role(cid, champ, st_b, dev, n_draws=32 if args.smoke else 2400, seed=7000 + r_i)  # noqa: E501
            set_b_eval_full[cid] = c_eval

    peak_vram = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0  # noqa: E501
    out = {
        "smoke": bool(args.smoke),
        "params": {"cv_chains": cv_ch, "cv_warmup": cv_warm, "cv_draws": cv_draws, "final_chains": fn_ch, "final_warmup": fn_warm, "final_draws_per_set": fn_draws, "n_boot": n_boot},  # noqa: E501
        "direct_sf_n": len(direct),
        "cv_group_counts": group_counts,
        "protocol_a_chronological": {"train_n": int(tr_a.size), "test_n": int(va_a.size), "elpd": elpd_a, "weights": {m: round(float(w_a[i]), 5) for i, m in enumerate(_MODELS)}, "ci95": {m: ci_a[i] for i, m in enumerate(_MODELS)}},  # noqa: E501
        "protocol_c_experiment_clustered": {"grouping": "HIERARCHICAL_PAPER_AND_EXPERIMENT_CONNECTED_COMPONENTS", "elpd": elpd_c, "weights": {m: round(float(w_c[i]), 5) for i, m in enumerate(_MODELS)}, "ci95": {m: ci_c[i] for i, m in enumerate(_MODELS)}},  # noqa: E501
        "cell_line_5fold": {"elpd": elpd_cl, "weights": {m: round(float(w_cl[i]), 5) for i, m in enumerate(_MODELS)}, "ci95": {m: ci_cl[i] for i, m in enumerate(_MODELS)}},  # noqa: E501
        "per_model_diagnostics": per_model_diag,
        "stacked_posterior_npz": str(npz_p.relative_to(REPO_ROOT)),
        "stacked_posterior_sha256": _sha256_raw(npz_p),
        "model_draw_counts_set_a": cnt_a, "model_draw_counts_set_b": cnt_b,
        "set_b_role_evaluations": set_b_eval_full,
        "elapsed_sec": round(time.perf_counter() - t0, 2), "peak_vram_gb": round(peak_vram, 4),
    }
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"L2 Phase 4A done in {out['elapsed_sec']:.2f}s | peak_vram={peak_vram:.4f} GB -> {out_p.name}")  # noqa: E501
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
