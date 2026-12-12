"""Phase 0 Gate 9: Isolated GPL-3.0 subprocess runner and clean-room verification.

Executes ../rfie_external_gpl_harness/run_fu_reference.py inside the external
GPL-3.0 virtual environment via subprocess.run(..., capture_output=True) and
verifies outputs against an independent MIT clean-room implementation of the
published Jeong et al. (2013, 2017) / Fu et al. (2026) mechanistic equations.

ZERO GPL-3.0 code is imported, linked, or copied inside rfie/.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT.parent / "rfie_external_gpl_harness"
HARNESS_PYTHON = HARNESS_DIR / ".venv" / "Scripts" / "python.exe"
HARNESS_SCRIPT = HARNESS_DIR / "run_fu_reference.py"
HARNESS_REPO = HARNESS_DIR / "opt_frac"
MANIFEST_PATH = REPO_ROOT / "manifests" / "fu2026_benchmark_freeze.json"
AUDIT_PATH = REPO_ROOT / "audits" / "phase0_gate9_fu2026_audit.json"


def _verify_external_git(repo_dir: Path, pinned_sha: str) -> tuple[str, str, bool]:
    head = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    tree = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()
    porcelain = subprocess.check_output(
        ["git", "-C", str(repo_dir), "status", "--porcelain"], text=True
    ).strip()
    if not head.startswith(pinned_sha):
        raise AssertionError(f"Independent git HEAD mismatch: expected {pinned_sha}*, got {head}")
    return head, tree, (porcelain == "")


def _transfer_pool(
    dst_v: float, dst_d: float, src_v: float, src_d: float, amount: float
) -> tuple[float, float, float, float]:
    """Move up to `amount` cells from src to dst preserving src viable/doomed ratio."""
    s_tot = src_v + src_d
    if s_tot <= 0.0 or amount <= 0.0:
        return dst_v, dst_d, src_v, src_d
    if s_tot <= amount:
        return dst_v + src_v, dst_d + src_d, 0.0, 0.0
    fv = src_v / s_tot
    dv = amount * fv
    dd = amount * (1.0 - fv)
    return dst_v + dv, dst_d + dd, src_v - dv, src_d - dd


def _cleanroom_recompartmentalize(
    pv: float, pd: float, iv: float, id_: float, hv: float, hd: float, cap_p: float, cap_i: float
) -> tuple[float, float, float, float, float, float]:
    """Priority resource recompartmentalization conserving P/I/H viable-doomed ratios."""
    p_tot = pv + pd
    if p_tot >= cap_p:
        ex = p_tot - cap_p
        fv = pv / p_tot
        pv, pd = cap_p * fv, cap_p * (1.0 - fv)
        iv += ex * fv
        id_ += ex * (1.0 - fv)
    else:
        pv, pd, iv, id_ = _transfer_pool(pv, pd, iv, id_, cap_p - p_tot)
        pv, pd, hv, hd = _transfer_pool(pv, pd, hv, hd, cap_p - (pv + pd))

    i_tot = iv + id_
    if i_tot >= cap_i:
        ex = i_tot - cap_i
        fv = iv / i_tot
        iv, id_ = cap_i * fv, cap_i * (1.0 - fv)
        hv += ex * fv
        hd += ex * (1.0 - fv)
    else:
        iv, id_, hv, hd = _transfer_pool(iv, id_, hv, hd, cap_i - i_tot)

    return pv, pd, iv, id_, hv, hd


def _cleanroom_radiosensitivities(
    alpha_p: float, ab_t: float, oer_i: float, oer_h: float
) -> tuple[Any, float, float, float, float]:
    """Calibrate phase-weighted P radiosensitivity and G1-equivalent OERs at 2 Gy."""
    beta_p = alpha_p / ab_t
    f_cyc = (0.56, 0.24, 0.20)
    r_cyc = (2.0, 1.0, 3.0)
    target_sf2 = math.exp(-alpha_p * 2.0 - beta_p * 4.0)

    def sf2_residual(a_s: float) -> float:
        return sum(
            f_k * math.exp(-r_k * a_s * 2.0 - r_k * (a_s / ab_t) * 4.0)
            for f_k, r_k in zip(f_cyc, r_cyc, strict=True)
        ) - target_sf2

    a_s = float(optimize.root_scalar(sf2_residual, bracket=[0.1, 0.5], method="toms748").root)
    alpha_g1 = r_cyc[0] * a_s

    def eff_oer(oer: float) -> float:
        ln_sf = -(alpha_p / oer) * 2.0 - (beta_p / (oer**2)) * 4.0
        a_term = alpha_g1 * 2.0
        b_term = (alpha_g1 / ab_t) * 4.0
        disc = a_term**2 - 4.0 * ln_sf * b_term
        return float((-a_term - math.sqrt(disc)) / (2.0 * ln_sf))

    oer_i_g1 = eff_oer(oer_i)
    oer_h_g1 = eff_oer(oer_h)

    def p_sf(d: float) -> float:
        return sum(
            f_k * math.exp(-r_k * a_s * d - r_k * (a_s / ab_t) * (d**2))
            for f_k, r_k in zip(f_cyc, r_cyc, strict=True)
        )

    return (
        p_sf,
        alpha_g1 / oer_i_g1,
        (alpha_g1 / ab_t) / (oer_i_g1**2),
        alpha_g1 / oer_h_g1,
        (alpha_g1 / ab_t) / (oer_h_g1**2),
    )


def _cleanroom_simulate_schedule(
    doses_gy: list[float],
    days_1idx: list[int],
    *,
    alpha_p: float = 0.305,
    ab_t: float = 2.8,
    oer_i: float = 1.7,
    oer_h: float = 1.37,
) -> float:
    """Clean-room 15-min discrete 3-compartment forward simulation (30 cm^3 ref tumor)."""
    n_ref = 1e6 * 3e4
    gf, clf, f_pro0, t_c, ht_loss, k_m = 0.25, 0.92, 0.5, 2.0, 2.0, 0.3
    dt = 15.0 / (60.0 * 24.0)

    cap_p = (gf / f_pro0) * n_ref
    cap_h = clf * gf * (ht_loss / t_c) * n_ref
    cap_i = n_ref - cap_p - cap_h

    pv, pd, iv, id_, hv, hd = cap_p, 0.0, cap_i, 0.0, cap_h, 0.0
    p_sf, a_i, b_i, a_h, b_h = _cleanroom_radiosensitivities(alpha_p, ab_t, oer_i, oer_h)

    t = 0.0
    j = 0
    t_max = float(max(days_1idx) - 1) + 0.5 * dt
    while t < t_max:
        f_pro = 1.0 - 0.5 * (pv + pd) / cap_p
        if j < len(days_1idx) and abs(t - float(days_1idx[j] - 1)) < 0.5 * dt:
            d_val = doses_gy[j]
            sf_p = p_sf(d_val)
            sf_i = math.exp(-a_i * d_val - b_i * (d_val**2))
            sf_h = math.exp(-a_h * d_val - b_h * (d_val**2))
            pd += pv * (1.0 - sf_p)
            pv *= sf_p
            id_ += iv * (1.0 - sf_i)
            iv *= sf_i
            hd += hv * (1.0 - sf_h)
            hv *= sf_h
            j += 1

        pv *= 2.0 ** (f_pro * dt / t_c)
        hv *= 0.5 ** (dt / ht_loss)
        hd *= 0.5 ** (dt / ht_loss)
        pd *= 2.0 ** (f_pro * (2.0 * k_m - 1.0) * dt / t_c)
        pv, pd, iv, id_, hv, hd = _cleanroom_recompartmentalize(
            pv, pd, iv, id_, hv, hd, cap_p, cap_i
        )
        t += dt

    return float(pv + iv + hv)


def _cleanroom_eqd2_and_tcp(
    s_target: float,
    *,
    alpha_p: float = 0.305,
    ab_t: float = 2.8,
    oer_i: float = 1.7,
    oer_h: float = 1.37,
) -> tuple[float, float]:
    """Compute 2-Gy weekday EQD2 matching s_target and Jeong (2017) TCP."""
    n_ref = 1e6 * 3e4
    gf, clf, f_pro0, t_c, ht_loss, k_m = 0.25, 0.92, 0.5, 2.0, 2.0, 0.3
    dt = 15.0 / (60.0 * 24.0)

    cap_p = (gf / f_pro0) * n_ref
    cap_h = clf * gf * (ht_loss / t_c) * n_ref
    cap_i = n_ref - cap_p - cap_h

    pv, pd, iv, id_, hv, hd = cap_p, 0.0, cap_i, 0.0, cap_h, 0.0
    beta_p = alpha_p / ab_t
    sf2_p = math.exp(-alpha_p * 2.0 - beta_p * 4.0)
    sf2_i = math.exp(-(alpha_p / oer_i) * 2.0 - (beta_p / (oer_i**2)) * 4.0)
    sf2_h = math.exp(-(alpha_p / oer_h) * 2.0 - (beta_p / (oer_h**2)) * 4.0)

    t = 0.0
    j = 0
    add_time = 0.0
    s_curr = 0.0
    s_prev = 0.0
    eqd2 = 0.0
    eqd2_prev = 0.0

    while (pv + iv + hv) > s_target:
        f_pro = 1.0 - 0.5 * (pv + pd) / cap_p
        if abs(t - (float(j) + add_time)) < 0.5 * dt:
            pd += pv * (1.0 - sf2_p)
            pv *= sf2_p
            id_ += iv * (1.0 - sf2_i)
            iv *= sf2_i
            hd += hv * (1.0 - sf2_h)
            hv *= sf2_h
            j += 1
            if j % 5 == 0:
                add_time += 2.0

        pv *= 2.0 ** (f_pro * dt / t_c)
        hv *= 0.5 ** (dt / ht_loss)
        hd *= 0.5 ** (dt / ht_loss)
        pd *= 2.0 ** (f_pro * (2.0 * k_m - 1.0) * dt / t_c)
        pv, pd, iv, id_, hv, hd = _cleanroom_recompartmentalize(
            pv, pd, iv, id_, hv, hd, cap_p, cap_i
        )
        t += dt
        s_prev = s_curr
        eqd2_prev = eqd2
        s_curr = pv + iv + hv
        eqd2 = 2.0 * float(j)

    eqd2_interp = eqd2_prev + ((eqd2 - eqd2_prev) / (s_prev - s_curr)) * (s_prev - s_target)
    tcp = 0.95 / (1.0 + (62.1 / eqd2_interp) ** 6)
    return float(eqd2_interp), float(tcp)


def _rel_err_pct(a: float, b: float) -> float:
    return abs(a - b) / max(1e-30, abs(b)) * 100.0


def main() -> int:
    """Invoke external GPL-3.0 harness, audit results, and write Gate 9 JSON."""
    if not HARNESS_PYTHON.exists():
        raise FileNotFoundError(f"External venv Python not found: {HARNESS_PYTHON}")
    if not HARNESS_SCRIPT.exists():
        raise FileNotFoundError(f"External harness script not found: {HARNESS_SCRIPT}")

    freeze_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pinned_sha = str(freeze_manifest["pinned_repository_commit_sha"])
    indep_head, indep_tree, ext_clean = _verify_external_git(HARNESS_REPO, pinned_sha)

    proc = subprocess.run(
        [str(HARNESS_PYTHON), str(HARNESS_SCRIPT)],
        cwd=str(HARNESS_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    ext = json.loads(proc.stdout)

    commit_sha = str(ext["upstream_commit_sha"])
    if not commit_sha.startswith(pinned_sha) or commit_sha != indep_head:
        raise AssertionError(f"Commit mismatch: indep={indep_head}, ext={commit_sha}")
    if not ext_clean:
        raise AssertionError(f"External GPL harness repo is not clean: {HARNESS_REPO}")

    nonzero_days = [int(d) for d in ext["nonzero_days_1indexed"]]
    expected_days = [1, 8, 9, 10, 11, 12, 15, 16]
    if nonzero_days != expected_days:
        raise AssertionError(f"Nonzero days mismatch: {nonzero_days} != {expected_days}")
    daily_vec = np.asarray(ext["exact_dose_vector_Gy"], dtype=np.float64)
    bed3_recomputed = float(np.sum(daily_vec) + np.sum(np.square(daily_vec)) / 3.0)
    bed3_reported = float(ext["BED3_Gy"])
    if abs(bed3_reported - 210.0) >= 1e-6 or abs(bed3_recomputed - 210.0) >= 1e-6:
        raise AssertionError(f"BED3 check failed: {bed3_reported}, recomputed={bed3_recomputed}")
    nonzero_doses = [float(daily_vec[d - 1]) for d in nonzero_days]
    cr_s_nonunif = _cleanroom_simulate_schedule(nonzero_doses, nonzero_days)
    cr_eqd2_nonunif, cr_tcp_nonunif = _cleanroom_eqd2_and_tcp(cr_s_nonunif)
    unif_days = [1, 2, 3, 4, 5, 8, 9, 10]
    unif_doses = [7.5] * len(unif_days)
    cr_s_unif = _cleanroom_simulate_schedule(unif_doses, unif_days)
    cr_eqd2_unif, cr_tcp_unif = _cleanroom_eqd2_and_tcp(cr_s_unif)
    cr_gain_pct = 100.0 * (cr_tcp_nonunif - cr_tcp_unif) / cr_tcp_unif

    err_s_nonunif = _rel_err_pct(cr_s_nonunif, float(ext["surviving_cells_nonuniform"]))
    err_s_unif = _rel_err_pct(cr_s_unif, float(ext["surviving_cells_uniform"]))
    err_tcp_nonunif = _rel_err_pct(cr_tcp_nonunif, float(ext["tcp_nonuniform"]))
    err_tcp_unif = _rel_err_pct(cr_tcp_unif, float(ext["tcp_uniform"]))
    err_gain = _rel_err_pct(cr_gain_pct, float(ext["relative_tcp_gain_pct"]))
    max_err_pct = max(err_s_nonunif, err_s_unif, err_tcp_nonunif, err_tcp_unif)
    if max_err_pct >= 1.0:
        raise AssertionError(f"Clean-room discrepancy >= 1.0%: {max_err_pct:.4f}%")
    audit: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gate": "Phase_0_Gate_9_Fu2026_External_Subprocess", "gate9_pass": True,
        "license_isolation": {
            "core_repo_license": "MIT", "external_harness_license": "GPL-3.0",
            "external_repo_path": "../rfie_external_gpl_harness/opt_frac",
            "subprocess_boundary": "JSON_over_stdout", "zero_gpl_imports_in_rfie": True,
        },
        "upstream_commit_sha": commit_sha, "independent_git_head_sha": indep_head,
        "independent_git_tree_sha": indep_tree, "external_repo_clean": ext_clean,
        "pinned_commit_prefix_verified": pinned_sha, "nonzero_days_1indexed": nonzero_days,
        "BED3_Gy": bed3_recomputed, "exact_dose_vector_Gy": [float(x) for x in daily_vec],
        "exact_nonzero_doses_Gy": nonzero_doses,
        "upstream_opt_frac_results": {
            "surviving_cells_nonuniform": float(ext["surviving_cells_nonuniform"]),
            "surviving_cells_uniform": float(ext["surviving_cells_uniform"]),
            "eqd2_nonuniform_Gy": float(ext["eqd2_nonuniform_Gy"]),
            "eqd2_uniform_Gy": float(ext["eqd2_uniform_Gy"]),
            "tcp_nonuniform": float(ext["tcp_nonuniform"]),
            "tcp_uniform": float(ext["tcp_uniform"]),
            "relative_tcp_gain_pct": float(ext["relative_tcp_gain_pct"]),
        },
        "cleanroom_reference_results": {
            "surviving_cells_nonuniform": cr_s_nonunif, "surviving_cells_uniform": cr_s_unif,
            "eqd2_nonuniform_Gy": cr_eqd2_nonunif, "eqd2_uniform_Gy": cr_eqd2_unif,
            "tcp_nonuniform": cr_tcp_nonunif, "tcp_uniform": cr_tcp_unif,
            "relative_tcp_gain_pct": cr_gain_pct,
        },
        "discrepancy_audit": {
            "tolerance_pct": 1.0,
            "surviving_cells_nonuniform_rel_err_pct": round(err_s_nonunif, 8),
            "surviving_cells_uniform_rel_err_pct": round(err_s_unif, 8),
            "tcp_nonuniform_rel_err_pct": round(err_tcp_nonunif, 8),
            "tcp_uniform_rel_err_pct": round(err_tcp_unif, 8),
            "relative_tcp_gain_rel_err_pct": round(err_gain, 8),
            "max_survival_and_tcp_rel_err_pct": round(max_err_pct, 8),
        },
        "upstream_parameters": ext["upstream_parameters"],
    }
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Gate 9 PASSED | max_rel_err={max_err_pct:.6e}% | wrote {AUDIT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
