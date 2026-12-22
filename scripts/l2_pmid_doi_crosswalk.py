"""PubMed PMID <-> DOI canonical alias crosswalk & component clustering helper (M-03)."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from rfie.config import REPO_ROOT

CROSSWALK_PATH: Path = REPO_ROOT / "manifests" / "level2" / "l2_pmid_doi_canonical_crosswalk.json"
_UA = "RFIE-Level2-Research/2.0 (mailto:drvishnu.a.245@gmail.com)"


def normalize_doi(raw: str) -> str | None:
    s = str(raw).strip().lower()
    for pref in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):  # noqa: E501
        if s.startswith(pref):
            s = s[len(pref) :].strip()
    return s if s.startswith("10.") else None


def normalize_source_id(raw: str) -> str:
    d = normalize_doi(raw)
    return d if d is not None else str(raw).strip().lower()


def load_or_build_pmid_doi_crosswalk(
    pmids: list[str], *, path: Path = CROSSWALK_PATH, force_refresh: bool = False
) -> dict[str, str | None]:
    """Fetch & freeze canonical PubMed PMID -> lowercased DOI mapping (batches of 200)."""
    uniq = sorted({str(p).strip() for p in pmids if str(p).strip().isdigit()})
    existing: dict[str, str | None] = {}
    if path.is_file() and not force_refresh:
        raw = json.loads(path.read_text(encoding="utf-8"))
        existing = {str(k): (normalize_doi(v) if isinstance(v, str) else None) for k, v in raw.get("pmid_to_doi", {}).items()}  # noqa: E501
    todo = [p for p in uniq if p not in existing]
    for i in range(0, len(todo), 200):
        batch = todo[i : i + 200]
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&id={','.join(batch)}&retmode=json"
        )
        for att in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": _UA})
                with urllib.request.urlopen(req, timeout=25.0) as resp:
                    res = json.loads(resp.read().decode("utf-8")).get("result", {})
                for pid in batch:
                    rec = res.get(pid, {})
                    doi_val: str | None = None
                    for aid in rec.get("articleids", []):
                        if str(aid.get("idtype", "")).lower() == "doi":
                            doi_val = normalize_doi(str(aid.get("value", "")))
                            break
                    existing[pid] = doi_val
                break
            except Exception as exc:
                if att == 2:
                    print(f"WARN PMID->DOI batch {i}: {exc}")
                time.sleep(1.0 * (att + 1))
        time.sleep(0.38)
    if todo or not path.is_file() or force_refresh:
        n_res = sum(1 for v in existing.values() if v is not None)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": "NCBI PubMed esummary articleids[idtype=doi]",
            "matsui_pmids_queried": len(uniq),
            "matsui_pmids_resolved_to_doi": n_res,
            "matsui_pmids_without_doi": len(uniq) - n_res,
            "pmid_to_doi": {k: existing[k] for k in sorted(existing)},
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return existing


def build_canonical_paper_clusters(
    df_sub: pd.DataFrame, pmid_to_doi: dict[str, str | None] | None = None
) -> tuple[pd.Series, pd.Series, int]:
    """Connected components over (norm_source_id, canonical_doi_from_pmid, lower_exp_key)."""
    cw = pmid_to_doi or {}
    raw_ids = df_sub["source_doi_or_id"].astype(str).tolist()
    exps = df_sub["experiment_identity_key"].astype(str).str.strip().str.lower().tolist()
    norm_ids = [normalize_source_id(r) for r in raw_ids]
    n = len(norm_ids)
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

    seen_tok: dict[str, int] = {}
    seen_exp: dict[str, int] = {}
    pmid_dois_seen: set[str] = set()
    direct_dois_seen: set[str] = set()
    for i in range(n):
        sid, ex = norm_ids[i], exps[i]
        toks: list[str] = []
        if sid and sid != "nan":
            toks.append(sid)
            if sid.startswith("pmid:"):
                pid = sid.split(":", 1)[1].strip()
                cdoi = cw.get(pid)
                if cdoi:
                    toks.append(cdoi)
                    pmid_dois_seen.add(cdoi)
            elif sid.startswith("10."):
                direct_dois_seen.add(sid)
        for tk in toks:
            if tk in seen_tok:
                _union(i, seen_tok[tk])
            else:
                seen_tok[tk] = i
        if ex and ex != "nan":
            if ex in seen_exp:
                _union(i, seen_exp[ex])
            else:
                seen_exp[ex] = i
    collisions = len(pmid_dois_seen & direct_dois_seen)
    comps = [f"PC_{_find(i)}" for i in range(n)]
    return pd.Series(norm_ids, index=df_sub.index), pd.Series(comps, index=df_sub.index), collisions
