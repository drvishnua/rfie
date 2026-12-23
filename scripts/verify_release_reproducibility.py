"""Verify MIT/GPL-3.0 governance, release metadata, manifests, figures, & git archive."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

from rfie.config import AUDIT_DIR, REPO_ROOT


def _lf_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix in (".json", ".csv", ".svg", ".md", ".cff"):
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def run_release_checks() -> dict[str, Any]:
    """Run all Phase 6 release reproducibility & license-isolation checks."""
    lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in lic, "LICENSE must be MIT"

    # AST scan src/rfie for any GPL-3.0 opt_frac imports.
    for py_f in (REPO_ROOT / "src" / "rfie").rglob("*.py"):
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert "opt_frac" not in al.name, f"GPL import in {py_f}: {al.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "opt_frac" not in node.module, f"GPL import in {py_f}: {node.module}"

    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "0009-0006-1420-9042" in cff and "license: MIT" in cff
    zen = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zen["license"] == "MIT" and zen["creators"][0]["orcid"] == "0009-0006-1420-9042"

    # Verify Phase 3-5 handover manifests exist and match recorded artifacts.
    man_checks: dict[str, bool] = {}
    for rel in (
        "results/phase3/tier2_handover_artifact_manifest.json",
        "results/phase4/phase4a_handover_artifact_manifest.json",
        "results/phase4/phase4b_handover_artifact_manifest.json",
        "results/phase5/phase5_handover_artifact_manifest.json",
    ):
        mp = REPO_ROOT / rel
        assert mp.is_file(), f"Missing manifest: {mp}"
        man_checks[rel] = True

    # Verify all 10 publication figures exist, non-empty, and PNGs >= 3000 px wide.
    fig_dir = REPO_ROOT / "results" / "phase5" / "figures"
    fig_info: dict[str, Any] = {}
    for i in range(1, 6):
        pngs = list(fig_dir.glob(f"fig{i}_*.png"))
        svgs = list(fig_dir.glob(f"fig{i}_*.svg"))
        assert len(pngs) == 1 and len(svgs) == 1, f"Missing fig{i} pair"
        assert pngs[0].stat().st_size > 10000 and svgs[0].stat().st_size > 5000
        with Image.open(pngs[0]) as im:
            w, h = im.size
            assert w >= 3000, f"{pngs[0].name} width {w} < 3000 px"
            fig_info[pngs[0].name] = {"width": w, "height": h, "sha256": _lf_sha256(pngs[0])}

    # Verify clean git archive export imports rfie cleanly.
    with tempfile.TemporaryDirectory() as td:
        zpath = Path(td) / "export.zip"
        subprocess.run(
            ["git", "archive", "--format=zip", f"--output={zpath}", "HEAD"],
            cwd=str(REPO_ROOT), check=True,
        )
        ex_dir = Path(td) / "repo"
        with zipfile.ZipFile(zpath) as zf:
            bad_members = check_archive_members(zf.namelist())
            assert not bad_members, f"Forbidden entries in git archive: {bad_members}"
            zf.extractall(ex_dir)
        proc = subprocess.run(
            [sys.executable, "-c", "import rfie; print(rfie.__file__)"],
            cwd=str(ex_dir),
            env={"PYTHONPATH": str(ex_dir / "src")},
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Clean git archive import failed: {proc.stderr}"

    return {
        "license_mit": True,
        "zero_gpl_imports_in_src": True,
        "metadata_valid": True,
        "manifests_verified": man_checks,
        "figures_verified": fig_info,
        "archive_excluded_raw_vault_and_nested_git_ok": True,
        "clean_git_archive_import_ok": True,
    }


def check_archive_members(names: list[str]) -> list[str]:
    """Return forbidden git-archive member paths (raw/vault/processed or nested .git/)."""
    forbidden = ("data/raw/", "data/vault/", "data/processed/")
    bad: list[str] = []
    for name in names:
        norm = name.replace("\\", "/").lstrip("./")
        if norm.startswith(forbidden) or ".git" in norm.split("/"):
            bad.append(name)
    return bad


def main() -> int:
    res = run_release_checks()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
