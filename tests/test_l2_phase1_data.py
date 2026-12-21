"""Deterministic verification tests for Level 2 Phase 1 data upgrades."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from rfie.config import REPO_ROOT


def test_invitro_v2_year_recovery_and_zero_leakage() -> None:
    """Verify >=90% publication-year recovery and zero chronological split leakage."""
    p = REPO_ROOT / "data" / "processed" / "level2" / "in_vitro_registry_v2.parquet"
    df = pd.read_parquet(p)
    direct = df[df["strict_photon_confirmed"].astype(bool) & df["surviving_fraction"].notna()]
    assert len(direct) == 2853
    cov = float(direct["publication_year_verified"].notna().mean())
    assert cov >= 0.90, f"Year coverage {cov:.3f} < 0.90"

    tr = direct[direct["protocol_a_chrono_split"] == "TRAIN"]
    te = direct[direct["protocol_a_chrono_split"] == "TEST"]
    assert len(tr) > 0 and len(te) > 0
    assert int(tr["publication_year_verified"].max()) < int(te["publication_year_verified"].min())
    assert len(set(tr["source_doi_or_id"]) & set(te["source_doi_or_id"])) == 0
    assert len(set(tr["experiment_identity_key"]) & set(te["experiment_identity_key"])) == 0


def test_portpy_alignment_and_dvh_normalization() -> None:
    """Verify exact DVH normalization and real CT-grounded MBD/MLD sanity across both sites."""
    for site in ("nsclc", "prostate"):
        p = REPO_ROOT / "data" / "processed" / "level2" / f"portpy_{site}_20bin_dvhs.parquet"
        df = pd.read_parquet(p)
        assert len(df) > 0
        assert df["d_ptv_median_gy"].min() > 0.0
        assert df["mean_body_dose_ratio"].min() > 0.0
        for _, r in df.iterrows():
            s_ok = np.asarray(r["s_Ok"], dtype=np.float64)
            v_ok = np.asarray(r["v_Ok"], dtype=np.float64)
            assert s_ok.size == 20 and v_ok.size == 20
            assert np.all(np.isfinite(s_ok)) and np.all(s_ok >= 0.0)
            assert np.all(np.isfinite(v_ok)) and np.all(v_ok >= 0.0)
            assert math.isclose(float(np.sum(v_ok)), 1.0, abs_tol=1e-9)
        if site == "nsclc":
            assert bool((df["mean_lung_dose_ratio"] > df["mean_body_dose_ratio"]).all())


def test_gitignore_excludes_raw_portpy_data() -> None:
    """Ensure gitignore prevents committing raw CC-BY-NC-4.0 patient files."""
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/raw/" in gi
    assert "data/processed/" in gi
    assert "*.parquet" in gi
    assert "*.dcm" in gi
    assert Path(REPO_ROOT / "manifests" / "level2" / "l2_data_provenance_manifest.json").is_file()
    aud = json.loads(
        (REPO_ROOT / "audits" / "level2" / "l2_phase1_ingestion_audit.json").read_text(encoding="utf-8")  # noqa: E501
    )
    assert aud["license"] == "cc-by-nc-4.0"
