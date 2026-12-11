"""Frozen manifest paths, protocol constants, and ScheduleVault schema definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
MANIFEST_DIR: Final[Path] = REPO_ROOT / "manifests"
PREREG_LOCK_DIR: Final[Path] = REPO_ROOT / "preregistration_lock"
AUDIT_DIR: Final[Path] = REPO_ROOT / "audits"

OSF_REGISTRATION_URL: Final[str] = "https://osf.io/b7nwa/"
PROTOCOL_VERSION: Final[str] = "RFIE_v3.4.9a"
TIER1_CANONICAL_SET_SHA256: Final[str] = (
    "272c3b719433e19ce6925e6f4591644f3c6b413778af419c921eba2cc3a538af"
)

FROZEN_MANIFEST_FILENAMES: Final[tuple[str, ...]] = (
    "clinical_ntcp_registry.csv",
    "fu2026_benchmark_freeze.json",
    "openkbp_release_manifest.json",
    "site_tumor_provenance.csv",
    "tier_b_synthetic_dvhs.json",
    "tumor_kinetics_priors.csv",
)

SCHEDULE_VAULT_SCHEMA: Final[tuple[tuple[str, str], ...]] = (
    ("schedule_id", "VARCHAR"),
    ("site_config", "VARCHAR"),
    ("lens", "VARCHAR"),
    ("domain", "VARCHAR"),
    ("n_active", "INTEGER"),
    ("ott_days", "DOUBLE"),
    ("max_dose_gy", "DOUBLE"),
    ("is_feasible", "BOOLEAN"),
    ("rejection_reason", "VARCHAR"),
    ("tcp_eot", "DOUBLE"),
    ("p_plus_indep", "DOUBLE"),
    ("max_oar_ntcp", "DOUBLE"),
    ("payload_json", "VARCHAR"),
)

SCHEDULE_VAULT_COLUMN_NAMES: Final[tuple[str, ...]] = tuple(
    name for name, _ in SCHEDULE_VAULT_SCHEMA
)

DEFAULT_VAULT_FLUSH_ROWS: Final[int] = 50_000
VAULT_PEAK_RSS_LIMIT_MB: Final[float] = 400.0
