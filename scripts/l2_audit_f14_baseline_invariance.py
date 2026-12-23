"""Reproducible 5-cohort F-14 audit: legacy n*d^2 vs exact weekday Markov baseline filter.

Evaluates every pre-filter candidate patient across all 5 clinical configurations
(1A_HNSCC_Pure, 1B_HNSCC_Hybrid, 2A_NSCLC_Belderbos_RT, 2B_NSCLC_Huang_CRT, 3_PROSTATE)
matching src/rfie/level2/l2_cohorts.py verbatim, writing:
  - audits/level2/l2_f14_candidate_level_comparison.csv
  - audits/level2/l2_f14_baseline_repair_invariance_audit.json
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch

from rfie.config import MANIFEST_DIR, REPO_ROOT
from rfie.level2.l2_cohorts import (
    _PORTPY_NSCLC_PQ,
    _PORTPY_PROSTATE_PQ,
    _STD_SPEC,
    _specs_for_config,
    _std_markov_qeff,
)
from rfie.physics.ntcp_cuda import (
    OarModelSpec,
    eval_huang_logistic_cuda,
    eval_lkb_from_qeff_cuda,
)
from rfie.search.arm0_and_lens2 import OPENKBP_PRIMARY_PARQUET, load_openkbp_hnscc_cohort

_AUD_DIR = REPO_ROOT / "audits" / "level2"
_OUT_CSV = _AUD_DIR / "l2_f14_candidate_level_comparison.csv"
_OUT_JSON = _AUD_DIR / "l2_f14_baseline_repair_invariance_audit.json"
_CLINICAL_CONFIGS: tuple[str, ...] = (
    "1A_HNSCC_Pure",
    "1B_HNSCC_Hybrid",
    "2A_NSCLC_Belderbos_RT",
    "2B_NSCLC_Huang_CRT",
    "3_PROSTATE",
)
_CSV_FIELDS = (
    "cohort_id",
    "patient_id",
    "old_worst_oar_ntcp",
    "new_worst_oar_ntcp",
    "abs_ntcp_diff",
    "old_eligible",
    "new_eligible",
    "membership_flipped",
)


def _sha256_meta(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _eval_patient_pair(
    specs: tuple[OarModelSpec, ...],
    st_by_oar: dict[str, torch.Tensor],
    vt_by_oar: dict[str, torch.Tensor],
    n_std: int,
    d_std: float,
    d_std_t: torch.Tensor,
    qeff_cache: dict[tuple[int, float, float], tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float, float, bool, bool]:
    old_worst = new_worst = max_org_diff = 0.0
    old_ok = new_ok = True
    d_tot_old = torch.tensor([[n_std * d_std]], dtype=torch.float64, device=device)
    q_eff_old = torch.tensor([n_std * d_std * d_std], dtype=torch.float64, device=device)
    for sp in specs:
        st, vt = st_by_oar[sp.organ_id], vt_by_oar[sp.organ_id]
        if sp.model_family == "LKB":
            nb, _, _ = eval_lkb_from_qeff_cuda(
                d_tot_old, q_eff_old, st, vt,
                float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
                float(sp.n_val or 1.0), float(sp.rho_o_gy),
            )
            key = (n_std, d_std, float(sp.t_half_o_h))
            if key not in qeff_cache:
                qeff_cache[key] = _std_markov_qeff(n_std, d_std, sp.t_half_o_h, device)
            d_tot_new, q_eff_new = qeff_cache[key]
            na, _, _ = eval_lkb_from_qeff_cuda(
                d_tot_new, q_eff_new, st, vt,
                float(sp.td50_gy or 1.0), float(sp.m_val or 0.1),
                float(sp.n_val or 1.0), float(sp.rho_o_gy),
            )
        else:
            nb = eval_huang_logistic_cuda(
                d_std_t, st, vt, con_chemo=1.0,
                intercept=float(sp.logistic_intercept or -3.13),
                beta_med=float(sp.logistic_beta1 or 0.0688),
                beta_chemo=float(sp.logistic_beta2 or 1.50),
            )
            na = nb
        ob, ov = float(nb.item()), float(na.item())
        old_worst = max(old_worst, ob)
        new_worst = max(new_worst, ov)
        max_org_diff = max(max_org_diff, abs(ov - ob))
        if ob > sp.tau + 1e-12:
            old_ok = False
        if ov > sp.tau + 1e-12:
            new_ok = False
    return old_worst, new_worst, max_org_diff, old_ok, new_ok


def run_audit(
    device: torch.device | None = None,
    *,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run exact pre-filter comparison across all 5 clinical configs and write CSV/JSON."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qeff_cache: dict[tuple[int, float, float], tuple[torch.Tensor, torch.Tensor]] = {}
    input_paths = (
        OPENKBP_PRIMARY_PARQUET,
        _PORTPY_NSCLC_PQ,
        _PORTPY_PROSTATE_PQ,
        MANIFEST_DIR / "clinical_ntcp_registry.csv",
        MANIFEST_DIR / "tier_b_synthetic_dvhs.json",
    )
    input_hashes = {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/"): _sha256_meta(p)
        for p in input_paths
    }

    rows: list[dict[str, Any]] = []
    cohorts_summary: dict[str, Any] = {}
    okbp = load_openkbp_hnscc_cohort(device=dev)
    portpy_dfs = {
        "nsclc": pd.read_parquet(_PORTPY_NSCLC_PQ),
        "prostate": pd.read_parquet(_PORTPY_PROSTATE_PQ),
    }

    for cid in _CLINICAL_CONFIGS:
        n_std, d_std, _ = _STD_SPEC[cid]
        d_std_t = torch.full((1, n_std), d_std, dtype=torch.float64, device=dev)
        specs_all = _specs_for_config(cid)
        if cid in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
            # Matches load_l2_cohort: HNSCC matched filter evaluates the 4 LKB OARs only.
            specs = tuple(sp for sp in specs_all if sp.model_family == "LKB")
            candidates: list[tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]]] = [
                (
                    str(pid),
                    {sp.organ_id: okbp.s_by_oar[sp.organ_id][pi : pi + 1].to(dtype=torch.float64, device=dev) for sp in specs},  # noqa: E501
                    {sp.organ_id: okbp.v_by_oar[sp.organ_id][pi : pi + 1].to(dtype=torch.float64, device=dev) for sp in specs},  # noqa: E501
                )
                for pi, pid in enumerate(okbp.case_ids)
            ]
        else:
            specs = specs_all
            df = portpy_dfs["nsclc" if cid.startswith("2") else "prostate"]
            oids = [sp.organ_id for sp in specs]
            candidates = []
            for pid, grp in df.groupby("patient_id", sort=True):
                g_map = {str(r["organ_id"]): r for _, r in grp.iterrows()}
                if not all(o in g_map for o in oids):
                    continue
                candidates.append((
                    str(pid),
                    {sp.organ_id: torch.tensor(np.asarray(g_map[sp.organ_id]["s_Ok"], dtype=np.float64), device=dev).unsqueeze(0) for sp in specs},  # noqa: E501
                    {sp.organ_id: torch.tensor(np.asarray(g_map[sp.organ_id]["v_Ok"], dtype=np.float64), device=dev).unsqueeze(0) for sp in specs},  # noqa: E501
                ))

        before_ids: list[str] = []
        after_ids: list[str] = []
        max_org_diff_c = 0.0
        max_worst_diff_c = 0.0
        for pid, s_map, v_map in candidates:
            ow, nw, od, ook, nok = _eval_patient_pair(
                specs, s_map, v_map, n_std, d_std, d_std_t, qeff_cache, dev
            )
            flipped = ook != nok
            wdiff = abs(nw - ow)
            max_org_diff_c = max(max_org_diff_c, od)
            max_worst_diff_c = max(max_worst_diff_c, wdiff)
            if ook:
                before_ids.append(pid)
            if nok:
                after_ids.append(pid)
            rows.append({
                "cohort_id": cid,
                "patient_id": pid,
                "old_worst_oar_ntcp": f"{ow:.12f}",
                "new_worst_oar_ntcp": f"{nw:.12f}",
                "abs_ntcp_diff": f"{wdiff:.12f}",
                "old_eligible": str(ook),
                "new_eligible": str(nok),
                "membership_flipped": str(flipped),
            })

        added = sorted(set(after_ids) - set(before_ids))
        removed = sorted(set(before_ids) - set(after_ids))
        cohorts_summary[cid] = {
            "n_candidates_evaluated": len(candidates),
            "filtered_oar_ids": [sp.organ_id for sp in specs],
            "before_count": len(before_ids),
            "after_count": len(after_ids),
            "added_ids": added,
            "removed_ids": removed,
            "max_abs_ntcp_diff": max_org_diff_c,
            "max_abs_worst_oar_ntcp_diff": max_worst_diff_c,
        }

    flipped_rows = [r for r in rows if r["membership_flipped"] == "True"]
    any_flip = bool(flipped_rows)
    if write_outputs:
        _AUD_DIR.mkdir(parents=True, exist_ok=True)
        with _OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(_CSV_FIELDS), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        csv_meta = _sha256_meta(_OUT_CSV)
    else:
        buf = "\n".join(
            [",".join(_CSV_FIELDS), *(",".join(str(r[c]) for c in _CSV_FIELDS) for r in rows)]
        ) + "\n"
        raw_b = buf.encode("utf-8")
        csv_meta = {
            "path": str(_OUT_CSV.relative_to(REPO_ROOT)).replace("\\", "/"),
            "bytes": len(raw_b),
            "sha256": hashlib.sha256(raw_b).hexdigest(),
        }
    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "audit_id": "F-14_baseline_repair_invariance_audit",
        "generator_script": "scripts/l2_audit_f14_baseline_invariance.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "software_release": "2.2.5",
        "old_formula": "complete_repair_shortcut: D_tot = n_std * d_std, Q_eff = n_std * d_std^2",
        "new_formula": (
            "weekday_finite_pulse_markov_lea_catcheside: "
            "t_i = ((i // 5) * 7 + (i % 5)) * 24.0 h, dose_rate = 360.0 Gy/h"
        ),
        "filter_note": (
            "1A/1B HNSCC matched filter evaluates the 4 LKB OARs matching load_l2_cohort; "
            "1B swallowing_spcm_sgl uses the fixed Tier-B Moderate_Sparing cohort DVH. "
            "CSV abs_ntcp_diff = |new_worst_oar_ntcp - old_worst_oar_ntcp|; "
            "JSON max_abs_ntcp_diff is the max across all patient x OAR pairs."
        ),
        "candidate_comparison_csv": {
            **csv_meta,
            "row_count": len(rows),
        },
        "input_file_hashes": input_hashes,
        "any_membership_flip": any_flip,
        "membership_invariance_confirmed": not any_flip,
        "flipped_row_count": len(flipped_rows),
        "reruns_required": any_flip,
        "cohorts": cohorts_summary,
    }
    if write_outputs:
        _OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def main() -> int:
    payload = run_audit()
    print(json.dumps({
        "any_membership_flip": payload["any_membership_flip"],
        "row_count": payload["candidate_comparison_csv"]["row_count"],
        "csv_sha256": payload["candidate_comparison_csv"]["sha256"],
        "cohorts": {
            k: {
                "n_candidates": v["n_candidates_evaluated"],
                "before": v["before_count"],
                "after": v["after_count"],
                "added": v["added_ids"],
                "removed": v["removed_ids"],
                "max_abs_ntcp_diff": v["max_abs_ntcp_diff"],
            }
            for k, v in payload["cohorts"].items()
        },
    }, indent=2))
    return 1 if payload["any_membership_flip"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
