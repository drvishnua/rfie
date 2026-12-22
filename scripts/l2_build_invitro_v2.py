"""Level 2 Phase 1 Step 1: Chronological in vitro publication-year recovery.

Builds data/processed/level2/in_vitro_registry_v2.parquet and
audits/level2/l2_invitro_year_audit.json from the existing v1 parquet and raw
registries using cached NCBI E-utilities (matsui_2019), STOREDB Excel row 4 +
Crossref (storedb_hrs_irr), and Zenodo API (clarifi).
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import openpyxl  # type: ignore[import-untyped]
import pandas as pd  # type: ignore[import-untyped]

from rfie.config import REPO_ROOT

_IN_PARQUET = REPO_ROOT / "data" / "processed" / "radiobio" / "in_vitro_registry.parquet"
_STOREDB_XLSX = REPO_ROOT / "data" / "raw" / "radiobio" / "storedb_hrs_irr" / "database_v2.xlsx"
_CACHE_NCBI = REPO_ROOT / "data" / "raw" / "radiobio" / "cache_ncbi_years.json"
_CACHE_CROSSREF = REPO_ROOT / "data" / "raw" / "radiobio" / "cache_crossref_years.json"
_OUT_PARQUET = REPO_ROOT / "data" / "processed" / "level2" / "in_vitro_registry_v2.parquet"
_OUT_AUDIT = REPO_ROOT / "audits" / "level2" / "l2_invitro_year_audit.json"
_UA = "RFIE-Level2-Research/2.0 (mailto:drvishnu.a.245@gmail.com)"
_YR_RE = re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _get_json(url: str, timeout: float = 20.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def _fetch_ncbi_years(pmids: list[str]) -> dict[str, int]:
    cache = _load_json(_CACHE_NCBI)
    todo = [p for p in sorted(set(pmids)) if p not in cache]
    for i in range(0, len(todo), 150):
        batch = todo[i : i + 150]
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&id={','.join(batch)}&retmode=json"
        )
        try:
            res = _get_json(url, timeout=25.0).get("result", {})
            for pmid in batch:
                rec = res.get(pmid, {})
                txt = f"{rec.get('sortpubdate', '')} {rec.get('pubdate', '')}"
                m = _YR_RE.search(txt)
                if m:
                    cache[pmid] = int(m.group(1))
        except Exception as exc:
            print(f"WARN NCBI batch {i}: {exc}")
        time.sleep(0.38)
    if todo:
        _save_json(_CACHE_NCBI, cache)
    return {k: int(v) for k, v in cache.items() if v is not None}


def _parse_storedb_excel_years() -> dict[str, int]:
    """Parse exact publication year from row 4 of each STOREDB dataset block."""
    wb = openpyxl.load_workbook(_STOREDB_XLSX, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    by_id: dict[str, int] = {}
    cur_id: int | None = None
    offset = 0
    for row in ws.iter_rows(values_only=True):
        c0 = row[0] if row else None
        if isinstance(c0, int) and 1 <= c0 <= 500 and offset != 3:
            # Start of new dataset block (Articles col holds integer dataset id)
            cur_id = c0
            offset = 1
            continue
        if cur_id is not None:
            if offset == 3:
                # Row 4 of block holds publication year (int or string)
                m = _YR_RE.search(str(c0 or ""))
                if m:
                    by_id[str(cur_id)] = int(m.group(1))
            offset += 1
    wb.close()
    return by_id


def _normalize_doi(raw: str) -> str | None:
    s = raw.strip().lower()
    for pref in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):  # noqa: E501
        if s.startswith(pref):
            s = s[len(pref) :].strip()
    return s if s.startswith("10.") else None


def _normalize_source_id(raw: str) -> str:
    d = _normalize_doi(raw)
    return d if d is not None else raw.strip().lower()


def _assign_paper_clusters(df_sub: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Connected components over (normalized_source_id, experiment_identity_key) (M-03)."""
    ids = df_sub["source_doi_or_id"].astype(str).map(_normalize_source_id).tolist()
    exps = df_sub["experiment_identity_key"].astype(str).str.strip().tolist()
    n = len(ids)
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

    seen_id: dict[str, int] = {}
    seen_exp: dict[str, int] = {}
    for i in range(n):
        sid, ex = ids[i], exps[i]
        if sid and sid != "nan":
            if sid in seen_id:
                _union(i, seen_id[sid])
            else:
                seen_id[sid] = i
        if ex and ex != "nan":
            if ex in seen_exp:
                _union(i, seen_exp[ex])
            else:
                seen_exp[ex] = i
    comps = [f"PC_{_find(i)}" for i in range(n)]
    return pd.Series(ids, index=df_sub.index), pd.Series(comps, index=df_sub.index)


def _fetch_crossref_years(dois: list[str]) -> dict[str, int]:
    cache = _load_json(_CACHE_CROSSREF)
    todo = [d for d in sorted(set(dois)) if d not in cache]
    for doi in todo:
        url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
        try:
            msg = _get_json(url, timeout=12.0).get("message", {})
            yr: int | None = None
            for k in ("published-print", "published-online", "issued", "created"):
                parts = msg.get(k, {}).get("date-parts", [[None]])
                if parts and parts[0] and isinstance(parts[0][0], int):
                    yr = int(parts[0][0])
                    break
            cache[doi] = yr
        except Exception:
            cache[doi] = None
        time.sleep(0.08)
    if todo:
        _save_json(_CACHE_CROSSREF, cache)
    return {k: int(v) for k, v in cache.items() if isinstance(v, int)}


def _fetch_zenodo_year(record_id: str) -> int | None:
    try:
        meta = _get_json(f"https://zenodo.org/api/records/{record_id}", timeout=15.0)
        pub = str(meta.get("metadata", {}).get("publication_date", "") or meta.get("created", ""))
        m = _YR_RE.search(pub)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _compute_chrono_split(df_direct: pd.DataFrame) -> tuple[dict[str, Any], dict[str, str]]:
    """Compute ~80/20 component-level chronological split on per-paper registries (M-03)."""
    chrono = df_direct[(~df_direct["is_single_compilation_release"]) & df_direct["publication_year_verified"].notna()].copy()  # noqa: E501
    norm_ids, comp_ids = _assign_paper_clusters(chrono)
    chrono["_norm_doi"] = norm_ids
    chrono["_comp_id"] = comp_ids
    yr_nunique = chrono.groupby("_comp_id")["publication_year_verified"].nunique()
    discordant_n = int((yr_nunique > 1).sum())
    comp_yr = chrono.groupby("_comp_id")["publication_year_verified"].max().sort_values()
    n_comps = len(comp_yr)
    years = sorted(int(y) for y in comp_yr.unique())
    best: dict[str, Any] | None = None
    best_map: dict[str, str] = {}
    for y_cut in years:
        tr_c = set(comp_yr[comp_yr <= y_cut].index)
        te_c = set(comp_yr[comp_yr > y_cut].index)
        if not tr_c or not te_c:
            continue
        tr_m = chrono["_comp_id"].isin(tr_c)
        te_m = chrono["_comp_id"].isin(te_c)
        n_tr, n_te = int(tr_m.sum()), int(te_m.sum())
        frac = n_te / max(len(chrono), 1)
        doi_ov = len(set(chrono.loc[tr_m, "_norm_doi"]) & set(chrono.loc[te_m, "_norm_doi"]))
        exp_ov = len(set(chrono.loc[tr_m, "experiment_identity_key"]) & set(chrono.loc[te_m, "experiment_identity_key"]))  # noqa: E501
        cand = {
            "cutoff_year_train_le": int(y_cut),
            "test_year_min": int(chrono.loc[te_m, "publication_year_verified"].min()),
            "test_year_max": int(chrono.loc[te_m, "publication_year_verified"].max()),
            "n_papers_total": n_comps, "n_papers_train": len(tr_c), "n_papers_test": len(te_c),
            "n_rows_total": len(chrono), "n_rows_train": n_tr, "n_rows_test": n_te,
            "test_row_fraction": round(frac, 4),
            "intra_component_year_discordant_count": discordant_n,
            "paper_cluster_overlap_count": len(tr_c & te_c),
            "doi_overlap_count": doi_ov, "experiment_key_overlap_count": exp_ov,
            "_score": abs(frac - 0.20),
        }
        if best is None or cand["_score"] < best["_score"]:
            best = cand
            best_map = {str(cid): ("TRAIN" if cid in tr_c else "TEST") for cid in comp_yr.index}
    assert best is not None, "Could not compute chronological split"
    assert best["paper_cluster_overlap_count"] == 0 and best["doi_overlap_count"] == 0 and best["experiment_key_overlap_count"] == 0  # noqa: E501
    best.pop("_score")
    row_labels = {str(idx): best_map[str(chrono.at[idx, "_comp_id"])] for idx in chrono.index}
    return best, row_labels


def main() -> int:
    df = pd.read_parquet(_IN_PARQUET).copy()
    is_direct = df["strict_photon_confirmed"].astype(bool) & df["surviving_fraction"].notna()

    # 1. Matsui PMIDs -> NCBI
    matsui_mask = df["source_registry"] == "matsui_2019"
    pmids = [
        str(x).split(":", 1)[1].strip()
        for x in df.loc[matsui_mask, "source_doi_or_id"].dropna().unique()
        if str(x).lower().startswith("pmid:")
    ]
    ncbi_years = _fetch_ncbi_years(pmids)

    # 2. STOREDB Excel row 4 + Crossref verification
    storedb_excel = _parse_storedb_excel_years()
    sdb_mask = df["source_registry"] == "storedb_hrs_irr"
    sdb_dois = [
        d for x in df.loc[sdb_mask, "source_doi_or_id"].dropna().unique()
        if (d := _normalize_doi(str(x))) is not None
    ]
    crossref_years = _fetch_crossref_years(sdb_dois)

    # 3. CLARIFi Zenodo release year
    clarifi_year = _fetch_zenodo_year("20710748")

    # Assign verified source-paper year separately from compilation release year (M-02).
    years_out: list[int | None] = []
    comp_years_out: list[int | None] = []
    srcs_out: list[str] = []
    is_comp: list[bool] = []
    discrepancies: list[dict[str, Any]] = []
    seen_disc: set[str] = set()

    for _, r in df.iterrows():
        reg = str(r["source_registry"])
        sid = str(r["source_doi_or_id"] or "")
        yr: int | None = None
        c_yr: int | None = None
        ys = "UNRESOLVED"
        comp = False
        if reg == "matsui_2019" and sid.lower().startswith("pmid:"):
            pid = sid.split(":", 1)[1].strip()
            if pid in ncbi_years:
                yr, ys = ncbi_years[pid], "NCBI_ESUMMARY"
        elif reg == "storedb_hrs_irr":
            meta = json.loads(str(r["raw_metadata_json"] or "{}"))
            ds_id = str(meta.get("dataset_id", ""))
            y_xl = storedb_excel.get(ds_id)
            doi = _normalize_doi(sid)
            y_cr = crossref_years.get(doi) if doi else None
            if y_xl is not None and y_cr is not None and y_xl != y_cr and sid not in seen_disc:
                seen_disc.add(sid)
                discrepancies.append({"doi": doi, "dataset_id": ds_id, "excel_yr": y_xl, "crossref_yr": y_cr})  # noqa: E501
            if y_cr is not None:
                yr, ys = y_cr, "CROSSREF_DOI"
            elif y_xl is not None:
                yr, ys = y_xl, "STOREDB_EXCEL_ROW4"
        elif reg == "clarifi":
            comp = True
            # Never mix compilation release year into publication_year_verified!
            if clarifi_year is not None:
                c_yr, ys = clarifi_year, "ZENODO_COMPILATION_RELEASE_ONLY"
        years_out.append(yr)
        comp_years_out.append(c_yr)
        srcs_out.append(ys)
        is_comp.append(comp)

    df["publication_year_verified"] = pd.Series(years_out, dtype="Int64")
    df["compilation_release_year"] = pd.Series(comp_years_out, dtype="Int64")
    df["year_source"] = srcs_out
    df["is_single_compilation_release"] = is_comp

    # Compute component-level chronological split strictly on direct-SF per-paper registries
    split_info, row_labels = _compute_chrono_split(df.loc[is_direct])
    df["protocol_a_chrono_split"] = "EXCLUDED_NON_DIRECT_OR_COMPILATION"
    for idx in df.index[is_direct]:
        if bool(df.at[idx, "is_single_compilation_release"]):
            df.at[idx, "protocol_a_chrono_split"] = "COMPILATION_SENSITIVITY_ONLY"
        elif str(idx) in row_labels:
            df.at[idx, "protocol_a_chrono_split"] = row_labels[str(idx)]

    _OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_OUT_PARQUET, index=False)

    d_df = df.loc[is_direct]
    cov_by_src: dict[str, dict[str, Any]] = {}
    for s, g in d_df.groupby("source_registry"):
        cov_by_src[str(s)] = {
            "n_rows": len(g),
            "n_with_year": int(g["publication_year_verified"].notna().sum()),
            "coverage_pct": round(100.0 * float(g["publication_year_verified"].notna().mean()), 2),
            "year_sources": g["year_source"].value_counts().to_dict(),
        }

    n_source_dated = int(d_df["publication_year_verified"].notna().sum())
    n_comp_only = int(d_df["is_single_compilation_release"].sum())
    audit = {
        "input_parquet": str(_IN_PARQUET.relative_to(REPO_ROOT)),
        "output_parquet": str(_OUT_PARQUET.relative_to(REPO_ROOT)),
        "total_rows": len(df),
        "direct_sf_rows": len(d_df),
        "source_paper_dated_n": n_source_dated,
        "compilation_release_only_n": n_comp_only,
        "direct_sf_with_year": n_source_dated,
        "direct_sf_coverage_pct": round(100.0 * n_source_dated / max(len(d_df), 1), 2),
        "source_paper_dated_coverage_pct": round(100.0 * n_source_dated / max(len(d_df) - n_comp_only, 1), 2),  # noqa: E501
        "clarifi_zenodo_year": clarifi_year,
        "coverage_by_source": cov_by_src,
        "storedb_excel_vs_crossref_discrepancies": discrepancies,
        "protocol_a_chronological_split": split_info,
    }
    _OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    _OUT_AUDIT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
