"""Pre-registration v3.4.9a verification gates and manifest parity tests."""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from rfie.config import (
    FROZEN_MANIFEST_FILENAMES,
    MANIFEST_DIR,
    PREREG_LOCK_DIR,
    REPO_ROOT,
    TIER1_CANONICAL_SET_SHA256,
)

PREREG_OPENKBP_MANIFEST_SHA256 = (
    "fce4d181c1234d9737e09e04b3389cea074ad30dc2f86d6508326a05d800f793"
)
AMENDED_OPENKBP_MANIFEST_SHA256 = (
    "3571a1eba237605fab99284b320e23154d32978357c3c0eac9dede6fdc67a951"
)

LAYER_ORDER: dict[str, int] = {
    "config": 0,
    "data": 1,
    "physics": 2,
    "ledger": 3,
    "search": 4,
    "calibration": 5,
    "simulation": 6,
    "stats": 6,
    "benchmarks": 6,
    "viz": 7,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verify_module(tmp_path: Path) -> ModuleType:
    verify_path = PREREG_LOCK_DIR / "verify_rfie_v3_4_9a.py"
    spec = importlib.util.spec_from_file_location("verify_rfie_v3_4_9a", verify_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Redirect outputs to pytest tmp_path so preregistration_lock/ stays untouched.
    mod.ROOT_DIR = tmp_path  # type: ignore[attr-defined]
    mod.MANIFEST_DIR = MANIFEST_DIR  # type: ignore[attr-defined]
    return mod


def test_manifest_byte_for_byte_parity() -> None:
    """Verify frozen manifest byte parity and OSF_Deviation_001 OpenKBP amendment."""
    lock_manifest_dir = PREREG_LOCK_DIR / "manifests"
    active_files = sorted(p.name for p in MANIFEST_DIR.iterdir() if p.is_file())
    lock_files = sorted(p.name for p in lock_manifest_dir.iterdir() if p.is_file())
    assert active_files == sorted(FROZEN_MANIFEST_FILENAMES)
    assert lock_files == sorted(FROZEN_MANIFEST_FILENAMES)

    for fname in FROZEN_MANIFEST_FILENAMES:
        active_path = MANIFEST_DIR / fname
        lock_path = lock_manifest_dir / fname
        if fname != "openkbp_release_manifest.json":
            assert _sha256_file(active_path) == _sha256_file(lock_path)
            assert active_path.read_bytes() == lock_path.read_bytes()
            continue

        assert _sha256_file(lock_path) == PREREG_OPENKBP_MANIFEST_SHA256
        assert _sha256_file(active_path) == AMENDED_OPENKBP_MANIFEST_SHA256
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
        active_data = json.loads(active_path.read_text(encoding="utf-8"))
        for key, val in lock_data.items():
            assert active_data[key] == val

        assert active_data["preregistered_min_eligible_required"] == 100
        dev = active_data["post_registration_deviation"]
        assert dev["deviation_addendum_id"] == "OSF_Deviation_001"
        assert dev["preregistered_min_eligible_required"] == 100
        assert dev["effective_min_eligible_required"] == 78
        assert (REPO_ROOT / "audits" / "OSF_Deviation_001_OpenKBP_Nmin.md").is_file()


def test_unidirectional_imports_and_gpl_isolation() -> None:
    """Enforce unidirectional rfie.* layer imports and zero GPL-3.0 opt_frac imports."""
    src_pkg = REPO_ROOT / "src" / "rfie"
    for py_file in src_pkg.rglob("*.py"):
        rel = py_file.relative_to(src_pkg)
        src_layer = rel.parts[0] if len(rel.parts) > 1 else None
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "opt_frac" not in alias.name
                    if src_layer in LAYER_ORDER and alias.name.startswith("rfie."):
                        tgt = alias.name.split(".")[1]
                        if tgt in LAYER_ORDER:
                            assert LAYER_ORDER[tgt] <= LAYER_ORDER[src_layer], (
                                f"Reverse import {alias.name} in {rel}"
                            )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "opt_frac" not in node.module
                if src_layer in LAYER_ORDER and node.module.startswith("rfie."):
                    tgt = node.module.split(".")[1]
                    if tgt in LAYER_ORDER:
                        assert LAYER_ORDER[tgt] <= LAYER_ORDER[src_layer], (
                            f"Reverse import {node.module} in {rel}"
                        )


def test_gate1_repair_kernel(tmp_path: Path) -> None:
    """Gate 1: Zero-warning safe repair functions and O(n) vs O(n^2) parity."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=1)
    assert res["gates"]["gate1_repair_kernel"]["pass"] is True


@pytest.mark.slow
def test_gate2_h2a_and_tier1_enumerator(tmp_path: Path) -> None:
    """Gate 2: H2a constrained proof and 282,320-schedule Tier 1 lattice SHA-256."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=2)
    gate2 = res["gates"]["gate2_h2a_and_tier1_enumerator"]
    assert gate2["pass"] is True
    assert gate2["tier1_canonical_set_sha256"] == TIER1_CANONICAL_SET_SHA256

    frozen = json.loads(
        (PREREG_LOCK_DIR / "tier1_benchmark_manifest.json").read_text(encoding="utf-8")
    )
    generated = json.loads((tmp_path / "tier1_benchmark_manifest.json").read_text(encoding="utf-8"))
    assert generated == frozen


def test_gate3_h2b_complete(tmp_path: Path) -> None:
    """Gate 3: H2b 3x3 finite-duration roots, singularity test, and 108-row CSV."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=3)
    assert res["gates"]["gate3_h2b_complete"]["pass"] is True
    with (tmp_path / "h2b_sensitivity_surface_108rows.csv").open(encoding="utf-8") as fg:
        gen_rows = list(csv.DictReader(fg))
    with (PREREG_LOCK_DIR / "h2b_sensitivity_surface_108rows.csv").open(encoding="utf-8") as ff:
        frozen_rows = list(csv.DictReader(ff))
    assert len(gen_rows) == 108
    assert len(frozen_rows) == 108
    for gr, fr in zip(gen_rows, frozen_rows, strict=True):
        assert gr.keys() == fr.keys()
        for col in gr:
            if col == "bed_residual_Gy":
                assert float(gr[col]) <= 1e-10
                assert float(fr[col]) <= 1e-10
            else:
                assert gr[col] == fr[col]


def test_gate4_hybrid_impulse_ode_all4sites(tmp_path: Path) -> None:
    """Gate 4: Multi-site Hybrid Impulse-ODE numerical invariants across all 4 sites."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=4)
    assert res["gates"]["gate4_hybrid_impulse_ode_all4sites"]["pass"] is True


@pytest.mark.slow
def test_gate5_multi_config_w95_5(tmp_path: Path) -> None:
    """Gate 5: Multi-config W_95/5 across primary biophysical N0 and Arm B fixed N0=1e7."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=5)
    assert res["gates"]["gate5_multi_config_w95_5_dual_N0"]["pass"] is True


@pytest.mark.slow
def test_gate6_iut_holm_and_copula(tmp_path: Path) -> None:
    """Gate 6: Site-level IUT Holm, Hoeffding C2/C4, C1/C3 stress, and 2-level copula."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=6)
    assert res["gates"]["gate6_site_iut_holm_openkbp_and_two_level_copula"]["pass"] is True


def test_gate7_six_state_structural_prototype(tmp_path: Path) -> None:
    """Gate 7: Clean-room 6-state conservation structural prototype."""
    mod = _load_verify_module(tmp_path)
    res = mod.run_all(selected_gate=7)
    assert res["gates"]["gate7_six_state_structural_prototype"]["pass"] is True
