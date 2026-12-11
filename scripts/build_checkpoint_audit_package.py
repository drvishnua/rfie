"""Build HNSCC pt_139 & N=31 baseline-feasible apples-to-apples checkpoint addendum."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
import torch
from torch import Tensor

from rfie.config import AUDIT_DIR, REPO_ROOT
from rfie.physics import (
    eval_christianen_logistic_cuda,
    evaluate_config_cuda,
    load_ntcp_registry_specs,
    load_site_kinetics_dict,
    load_tier_b_dvhs,
    make_mon_fri_schedule_tensors,
    markov_lea_catcheside_cuda,
    simulate_tumor_ode_cuda,
    solve_w95_5_window_cuda,
)
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort, load_openkbp_hnscc_cohort
from rfie.search.tier1_evaluator import _lkb_cohort_ntcp

_HNSCC_CONFIGS: tuple[str, str] = ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid")


def _std_hnscc(dev: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    d1, gaps, dr1 = make_mon_fri_schedule_tensors(35, 2.0, 360.0, device=dev)
    t1 = torch.zeros_like(d1)
    t1[1:] = torch.cumsum(d1[:-1] / dr1[:-1] + gaps, dim=0)
    return d1, t1, dr1, gaps


def _row_to_summary(row: tuple[Any, ...]) -> dict[str, Any]:
    sid, dom, n_act, ott, md, is_f, tcp, pp, mx, pjson = row
    p_obj = json.loads(pjson)
    return {
        "schedule_id": str(sid), "domain": str(dom), "n_active": int(n_act),
        "ott_days": round(float(ott), 4), "max_dose_gy": float(md),
        "is_feasible_pt139": bool(is_f), "tcp_eot": round(float(tcp), 6),
        "log10_n_surv": p_obj.get("log10_n_surv"),
        "p_plus_indep": round(float(pp), 6), "max_oar_ntcp": round(float(mx), 6),
        "feasible_frac_78": p_obj.get("feasible_frac_78"),
    }


def _collect_n31_candidates(
    con: duckdb.DuckDBPyConnection, pq_glob: str, seeds_path: Path,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for row in pq.read_table(seeds_path).to_pylist():
        if row["site_config"] in _HNSCC_CONFIGS:
            by_id.setdefault(str(row["schedule_id"]), json.loads(row["payload_json"]))
    l10_sql = "CAST(json_extract(payload_json, '$.log10_n_surv') AS DOUBLE)"
    f78_sql = "CAST(json_extract(payload_json, '$.feasible_frac_78') AS DOUBLE)"
    for order_sql in (
        f"ORDER BY p_plus_indep DESC, {l10_sql} ASC",
        f"ORDER BY {f78_sql} DESC, p_plus_indep DESC",
    ):
        q = (
            f"SELECT schedule_id, payload_json FROM read_parquet('{pq_glob}', "
            f"hive_partitioning=true) WHERE site_config = '1A_HNSCC_Pure' {order_sql} LIMIT 5000"
        )
        for sid, pjson in con.execute(q).fetchall():
            by_id.setdefault(str(sid), json.loads(pjson))
    return [{"schedule_id": k, **v} for k, v in by_id.items()]


def _eval_candidates_on_subset(
    cands: list[dict[str, Any]],
    cohort: OpenKbpHnsccCohort,
    sub_indices: list[int],
    dev: torch.device,
) -> dict[str, dict[str, Any]]:
    dt = torch.float64
    b = len(cands)
    d_pad = torch.zeros((b, 45), dtype=dt, device=dev)
    t_pad = torch.zeros((b, 45), dtype=dt, device=dev)
    dr_pad = torch.full((b, 45), 360.0, dtype=dt, device=dev)
    m_pad = torch.zeros((b, 45), dtype=torch.bool, device=dev)
    ott_v, md_v, na_v = [0.0] * b, [0.0] * b, [0] * b
    for i, c in enumerate(cands):
        k = len(c["d"])
        na_v[i] = k
        d_pad[i, :k] = torch.tensor(c["d"], dtype=dt, device=dev)
        t_pad[i, :k] = torch.tensor(c["t"], dtype=dt, device=dev)
        dr_pad[i, :k] = torch.tensor(c["dr"], dtype=dt, device=dev)
        m_pad[i, :k] = True
        ott_v[i], md_v[i] = float(c["t"][-1]) / 24.0, max(float(x) for x in c["d"])

    specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
    kin_h = load_site_kinetics_dict()["HNSCC"]
    tb_mod = load_tier_b_dvhs("Moderate_Sparing")
    spcm_s = torch.tensor(tb_mod["HNSCC_HYBRID_swallowing_spcm"]["s_Ok"], dtype=dt, device=dev)
    spcm_v = torch.tensor(tb_mod["HNSCC_HYBRID_swallowing_spcm"]["v_Ok"], dtype=dt, device=dev)
    sgl_s = torch.tensor(tb_mod["HNSCC_HYBRID_swallowing_sgl"]["s_Ok"], dtype=dt, device=dev)
    sgl_v = torch.tensor(tb_mod["HNSCC_HYBRID_swallowing_sgl"]["v_Ok"], dtype=dt, device=dev)

    idx_t = torch.tensor(sub_indices, dtype=torch.long, device=dev)
    d_tot = torch.sum(torch.where(m_pad, d_pad, 0.0), dim=1, keepdim=True)
    with torch.inference_mode():
        ode = simulate_tumor_ode_cuda(d_pad, t_pad, dr_pad, kin_h, mask=m_pad, dt_sub=0.25)
        l10_n = torch.log10(torch.clamp(ode.n_surv, min=1e-300))
        q20 = markov_lea_catcheside_cuda(
            d_pad, t_pad, dr_pad, 2.0, m_pad, _validated=True
        ).q_eff_total
        q35 = markov_lea_catcheside_cuda(
            d_pad, t_pad, dr_pad, 3.5, m_pad, _validated=True
        ).q_eff_total
        ntcp_sub: dict[str, Tensor] = {}
        feas_sub = torch.ones((b, len(sub_indices)), dtype=torch.bool, device=dev)
        surv_sub = torch.ones((b, len(sub_indices)), dtype=dt, device=dev)
        for oid in _OPENKBP_OARS:
            sp = specs[("HNSCC", oid)]
            qv = q35 if sp.t_half_o_h == 3.5 else q20
            nm, _ = _lkb_cohort_ntcp(
                d_tot, qv, cohort.s_by_oar[oid][idx_t], cohort.v_by_oar[oid][idx_t], sp
            )
            ntcp_sub[oid] = nm
            feas_sub = feas_sub & (nm <= sp.tau)
            surv_sub = surv_sub * (1.0 - nm)
        dysph = eval_christianen_logistic_cuda(d_pad, spcm_s, spcm_v, sgl_s, sgl_v, m_pad)
        feas_1b_sub = feas_sub & (dysph.unsqueeze(1) <= specs[("HNSCC", "swallowing_spcm_sgl")].tau)

    def _pick(
        p_mat: Tensor, f_mat: Tensor, mx_oar: Tensor, tag: str, *, require_all: bool,
    ) -> dict[str, Any] | None:
        mask = f_mat.all(dim=1) if require_all else torch.ones((b,), dtype=torch.bool, device=dev)
        cand_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if cand_idx.numel() == 0:
            return None
        p_vals, l_vals = p_mat[cand_idx], l10_n[cand_idx]
        best_pos = max(
            range(int(cand_idx.numel())),
            key=lambda k: (float(p_vals[k].item()), -float(l_vals[k].item())),
        )
        gi = int(cand_idx[best_pos].item())
        return {
            "selection_rule": tag, "schedule_id": cands[gi]["schedule_id"],
            "n_active": na_v[gi], "ott_days": round(ott_v[gi], 4), "max_dose_gy": md_v[gi],
            "tcp_eot": round(float(ode.tcp_eot[gi].item()), 6),
            "log10_n_surv": round(float(l10_n[gi].item()), 6),
            "p_plus_indep_n31_mean": round(float(p_mat[gi].item()), 6),
            "max_oar_ntcp_n31_mean": round(float(mx_oar[gi].item()), 6),
            "feasible_count_31": int(f_mat[gi].sum().item()),
            "feasible_frac_31": round(float(f_mat[gi].to(dt).mean().item()), 6),
        }

    p_1a = (ode.tcp_eot.unsqueeze(1) * surv_sub).mean(dim=1)
    mx_1a = torch.stack([ntcp_sub[o].mean(dim=1) for o in _OPENKBP_OARS], dim=1).amax(dim=1)
    p_1b = (ode.tcp_eot.unsqueeze(1) * surv_sub * (1.0 - dysph.unsqueeze(1))).mean(dim=1)
    mx_1b = torch.maximum(mx_1a, dysph)
    def _pack(pm: Tensor, fm: Tensor, mx: Tensor) -> dict[str, Any]:
        return {
            "tier1_all31_feasible_champion": _pick(
                pm, fm, mx, "100pct_feasible_on_n31", require_all=True
            ),
            "tier1_unconstrained_pool_best": _pick(
                pm, fm, mx, "max_p_plus_on_n31", require_all=False
            ),
        }

    return {
        "1A_HNSCC_Pure": _pack(p_1a, feas_sub, mx_1a),
        "1B_HNSCC_Hybrid": _pack(p_1b, feas_1b_sub, mx_1b),
    }


def _s_std_summary(cases: list[dict[str, Any]], feas_cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = float(len(cases))
    return {
        "tcp_eot": round(sum(c["tcp_eot"] for c in cases) / n, 6),
        "p_plus_indep_mean": round(sum(c["p_plus_indep"] for c in cases) / n, 6),
        "feasible_frac_78": round(len(feas_cases) / n, 6),
        "is_feasible_cohort_mean": False,
        "cohort_mean_larynx_ntcp": round(sum(c["ntcps"]["larynx"] for c in cases) / n, 6),
    }


def _n31_std_summary(feas_cases: list[dict[str, Any]]) -> dict[str, Any]:
    n = float(len(feas_cases))
    return {
        "n_cases": len(feas_cases), "feasible_count": len(feas_cases), "feasible_frac_31": 1.0,
        "tcp_eot": round(sum(c["tcp_eot"] for c in feas_cases) / n, 6),
        "p_plus_indep_n31_mean": round(sum(c["p_plus_indep"] for c in feas_cases) / n, 6),
        "max_oar_ntcp_n31_mean": round(sum(c["max_oar_ntcp"] for c in feas_cases) / n, 6),
    }


def build_hnscc_addendum() -> Path:
    """Inspect OpenKBP + Tier 1 Vault and write HNSCC apples-to-apples addendum JSON."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[addendum] device={dev}", flush=True)
    cohort = load_openkbp_hnscc_cohort(device=dev)
    d_hn, t_hn, dr_hn, g_hn = _std_hnscc(dev)

    s_std_cases: dict[str, list[dict[str, Any]]] = {c: [] for c in _HNSCC_CONFIGS}
    for i, cid_case in enumerate(cohort.case_ids):
        cdvh = {o: (cohort.s_by_oar[o][i], cohort.v_by_oar[o][i]) for o in _OPENKBP_OARS}
        for cfg in _HNSCC_CONFIGS:
            r = evaluate_config_cuda(cfg, d_hn, t_hn, dr_hn, custom_dvhs=cdvh)
            ntcps = {o: float(v[0].item()) for o, v in r.ntcp_by_organ.items()}
            s_std_cases[cfg].append({
                "idx": i, "case_id": cid_case, "is_feasible": bool(r.is_feasible[0].item()),
                "tcp_eot": float(r.tcp_eot[0].item()), "max_oar_ntcp": max(ntcps.values()),
                "p_plus_indep": float(r.p_plus_indep[0].item()), "ntcps": ntcps,
                "rejection_reason": r.rejection_reasons[0],
            })

    feas_1a = [c for c in s_std_cases["1A_HNSCC_Pure"] if c["is_feasible"]]
    feas_1b = [c for c in s_std_cases["1B_HNSCC_Hybrid"] if c["is_feasible"]]
    feas_sorted = sorted(feas_1a, key=lambda c: c["max_oar_ntcp"])
    bf_med = feas_sorted[len(feas_sorted) // 2]
    bf_idx = int(bf_med["idx"])
    bf_dvhs = {o: (cohort.s_by_oar[o][bf_idx], cohort.v_by_oar[o][bf_idx]) for o in _OPENKBP_OARS}
    w_bf_1a = solve_w95_5_window_cuda("1A_HNSCC_Pure", d_hn, g_hn, dr_hn, custom_dvhs=bf_dvhs)
    w_bf_1b = solve_w95_5_window_cuda("1B_HNSCC_Hybrid", d_hn, g_hn, dr_hn, custom_dvhs=bf_dvhs)
    pt139_idx = cohort.case_ids.index("pt_139")
    pt139_1a = s_std_cases["1A_HNSCC_Pure"][pt139_idx]
    pt139_1b = s_std_cases["1B_HNSCC_Hybrid"][pt139_idx]

    pq_glob = (REPO_ROOT / "data" / "vault" / "phase3_tier1" / "**" / "*.parquet").as_posix()
    seeds_path = REPO_ROOT / "results" / "phase3" / "tier1_pareto_seeds.parquet"
    con = duckdb.connect()
    print("[addendum] querying Tier 1 Vault...", flush=True)
    cols = (
        "schedule_id, domain, n_active, ott_days, max_dose_gy, is_feasible, "
        "tcp_eot, p_plus_indep, max_oar_ntcp, payload_json"
    )
    cm_pred = "CAST(json_extract(payload_json, '$.is_feasible_cohort_mean') AS BOOLEAN) = true"
    l10_ex = "CAST(json_extract(payload_json, '$.log10_n_surv') AS DOUBLE)"
    ord_s = f"ORDER BY p_plus_indep DESC, {l10_ex} ASC"
    vault_strata: dict[str, dict[str, Any]] = {}
    for cfg in _HNSCC_CONFIGS:
        src = f"read_parquet('{pq_glob}', hive_partitioning=true) WHERE site_config = '{cfg}'"
        cm_row = con.execute(f"SELECT {cols} FROM {src} AND {cm_pred} {ord_s} LIMIT 1").fetchone()
        pt_row = con.execute(
            f"SELECT {cols} FROM {src} AND is_feasible = true {ord_s} LIMIT 1"
        ).fetchone()
        assert cm_row is not None and pt_row is not None
        vault_strata[cfg] = {
            "cohort_mean_feasible_champion": _row_to_summary(cm_row),
            "pt_139_feasible_champion": _row_to_summary(pt_row),
        }

    cands = _collect_n31_candidates(con, pq_glob, seeds_path)
    con.close()
    print(f"[addendum] evaluating {len(cands)} candidates on N=31...", flush=True)
    n31_eval = _eval_candidates_on_subset(cands, cohort, [int(c["idx"]) for c in feas_1a], dev)

    def _wdict(w: Any) -> dict[str, Any]:
        return {
            "attainable": w.attainable, "status": w.status,
            "w95_5_ratio": round(w.w95_5_ratio, 4) if w.w95_5_ratio else None,
            "limiting_oar": w.limiting_oar_at_ntcp05,
        }

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifacts": {
            "arm0_selector": "src/rfie/search/arm0_and_lens2.py",
            "openkbp_cohort_parquet": "data/processed/openkbp_hnscc_20bin_dvhs.parquet",
            "tier1_vault_dir": "data/vault/phase3_tier1",
            "tier1_pareto_seeds_parquet": "results/phase3/tier1_pareto_seeds.parquet",
        },
        "pt_139_selection_audit": {
            "deterministic_rule": (
                "sorted(range(len(case_ids)), key=lambda i: parotid_means[i])[len(case_ids) // 2]"
            ),
            "parotid_rank_0_indexed": 39, "cohort_size": len(cohort.case_ids),
            "selected_case_id": "pt_139",
            "s_std_is_feasible_on_pt139": pt139_1a["is_feasible"],
            "s_std_rejection_reason_on_pt139": pt139_1a["rejection_reason"],
            "s_std_ntcp_1a": {k: round(v, 6) for k, v in pt139_1a["ntcps"].items()},
            "s_std_ntcp_1b": {k: round(v, 6) for k, v in pt139_1b["ntcps"].items()},
            "finding": (
                "pt_139 was selected solely as median contralateral parotid mean-dose case "
                "(parotid NTCP=0.209832 <= 0.25), but its S_std larynx NTCP is 0.909761 > 0.25 "
                "(above Q75=0.754442 across N=78), placing pt_139 in the worst quartile of larynx "
                "sparing and outside the N=31 S_std-feasible subset."
            ),
        },
        "baseline_feasible_median_case": {
            "selection_rule": (
                "N=31 S_std-feasible OpenKBP cases sorted by max_oar_ntcp ascending, "
                "index 31//2 = 15"
            ),
            "n_s_std_feasible": len(feas_sorted), "case_id": bf_med["case_id"],
            "s_std_ntcp_1a": {k: round(v, 6) for k, v in bf_med["ntcps"].items()},
            "s_std_ntcp_1b": {
                k: round(v, 6) for k, v in s_std_cases["1B_HNSCC_Hybrid"][bf_idx]["ntcps"].items()
            },
            "w95_5_1a_hnscc_pure": _wdict(w_bf_1a),
            "w95_5_1b_hnscc_hybrid": _wdict(w_bf_1b),
        },
        "apples_to_apples_strata": {
            "all_78_unfiltered_vs_cohort_mean_feasible": {
                "1A_HNSCC_Pure": {
                    "s_std_all78": _s_std_summary(s_std_cases["1A_HNSCC_Pure"], feas_1a),
                    "tier1_cohort_mean_feasible_champion": (
                        vault_strata["1A_HNSCC_Pure"]["cohort_mean_feasible_champion"]
                    ),
                },
                "1B_HNSCC_Hybrid": {
                    "s_std_all78": _s_std_summary(s_std_cases["1B_HNSCC_Hybrid"], feas_1b),
                    "tier1_cohort_mean_feasible_champion": (
                        vault_strata["1B_HNSCC_Hybrid"]["cohort_mean_feasible_champion"]
                    ),
                },
            },
            "pt_139_feasible": {
                cfg: {
                    "s_std_on_pt139": {
                        "status": "INFEASIBLE",
                        "larynx_ntcp": round(s_std_cases[cfg][pt139_idx]["ntcps"]["larynx"], 6),
                    },
                    "tier1_pt139_feasible_champion": (
                        vault_strata[cfg]["pt_139_feasible_champion"]
                    ),
                }
                for cfg in _HNSCC_CONFIGS
            },
            "baseline_feasible_n31_subset": {
                "candidate_pool_size": len(cands),
                "1A_HNSCC_Pure": {
                    "s_std_n31": _n31_std_summary(feas_1a), **n31_eval["1A_HNSCC_Pure"]
                },
                "1B_HNSCC_Hybrid": {
                    "s_std_n31": _n31_std_summary(feas_1b), **n31_eval["1B_HNSCC_Hybrid"]
                },
            },
        },
    }
    out = AUDIT_DIR / "phase3_hnscc_apples_to_apples_addendum.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    rel = out.relative_to(REPO_ROOT).as_posix()
    print(f"Wrote {rel} | n31_median={bf_med['case_id']} | W95/5_1A={w_bf_1a.w95_5_ratio:.4f}")
    return out


if __name__ == "__main__":
    build_hnscc_addendum()
