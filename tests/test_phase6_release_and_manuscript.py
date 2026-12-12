"""Tests for Phase 6 release reproducibility & automated manuscript verification."""

from __future__ import annotations

import subprocess
import sys

from rfie.config import REPO_ROOT


def test_phase6_release_reproducibility() -> None:
    """Verify MIT license, zero GPL imports, CITATION.cff/.zenodo.json, figures, & git archive."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_release_reproducibility.py")],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Release check failed:\n{proc.stdout}\n{proc.stderr}"


def test_phase6_manuscript_numbers_and_qualifications() -> None:
    """Verify manuscript & tables match results_summary.json and carry mandatory disclaimers."""
    if not (REPO_ROOT / "results" / "phase5" / "results_summary.json").is_file():
        return
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_manuscript_numbers.py")],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"Manuscript check failed:\n{proc.stdout}\n{proc.stderr}"
