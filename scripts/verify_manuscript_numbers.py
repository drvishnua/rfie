"""Programmatic manuscript number & qualification auditor (Phase 6 / R7)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rfie.config import AUDIT_DIR, REPO_ROOT

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_green_journal_bundle import verify_green_journal_bundle
from verify_release_reproducibility import run_release_checks


def audit_manuscript_and_tables() -> dict[str, Any]:
    """Verify Green Journal manuscript, supplement, static CSVs, and DOCX outputs."""
    gj = verify_green_journal_bundle()
    t_dir = REPO_ROOT / "manuscript" / "tables"
    tables = sorted(p.name for p in t_dir.glob("table*.md"))
    assert len(tables) == 5, f"Expected 5 tables, got {tables}"
    for t_name in tables:
        lines = (t_dir / t_name).read_text(encoding="utf-8").splitlines()
        assert len(lines) >= 6, f"Table {t_name} unexpectedly short ({len(lines)} lines)"
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript_checked": "manuscript/green_journal/manuscript_main_green_journal.md",
        "tables_verified": tables,
        "green_journal_bundle": gj,
        "phase6_pass": True,
    }


def main() -> int:
    rel = run_release_checks()
    ms = audit_manuscript_and_tables()
    out = {"release_checks": rel, "manuscript_audit": ms}
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    p = AUDIT_DIR / "phase6_manuscript_and_release_audit.json"
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Manuscript & release audit PASSED -> {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
