"""RFIE Protocol v3.4.9a — Complete 16-Row Prespecified Two-Level NTCP Sensitivity Framework.

Strictly separates Level 1 outer epistemic population-parameter sensitivity (shared across
all V patients in outer replicate r; MLE-centered CI-/SD-/CV-width-informed truncated
approximations + separate lognormal repair half-time assumptions + 4K x 4K copula scenarios)
from Level 2 inner patient-level intrinsic susceptibility (LKB multiplicative TD50 shift
sigma_pat; logistic random intercept ONLY sigma_logit, with zero random slopes).
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats


def load_ntcp_registry_specs(csv_path: Path | str) -> list[dict[str, Any]]:
    """Load all 16 organ specs with complete numeric outer-uncertainty fields from CSV."""
    specs: list[dict[str, Any]] = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mf = r["model_family"]
            key = f"{r['site_id']}__{r['organ_id']}"
            spec: dict[str, Any] = {
                "name": key,
                "site_id": r["site_id"],
                "mode_scope": r["mode_scope"],
                "organ_id": r["organ_id"],
                "model_family": mf,
                "outer_param_source": r["outer_param_source"],
                "outer_dist_family": r["outer_dist_family"],
                "p0_sd": float(r["outer_p0_sd"]),
                "p0_units": r["outer_p0_units"],
                "p0_tmin": float(r["outer_p0_trunc_min"]),
                "p0_tmax": float(r["outer_p0_trunc_max"]),
                "p1_sd": float(r["outer_p1_sd"]),
                "p1_units": r["outer_p1_units"],
                "p1_tmin": float(r["outer_p1_trunc_min"]),
                "p1_tmax": float(r["outer_p1_trunc_max"]),
                "p2_mode": r["outer_p2_mode"],
                "p2_sd": float(r["outer_p2_sd"]),
                "p2_units": r["outer_p2_units"],
                "p2_tmin": float(r["outer_p2_trunc_min"]),
                "p2_tmax": float(r["outer_p2_trunc_max"]),
                "p0_implied_q025": float(r["outer_p0_implied_q025"]),
                "p0_implied_q975": float(r["outer_p0_implied_q975"]),
                "p1_implied_q025": float(r["outer_p1_implied_q025"]),
                "p1_implied_q975": float(r["outer_p1_implied_q975"]),
                "p2_implied_q025": (
                    float(r["outer_p2_implied_q025"]) if r["outer_p2_implied_q025"] != "" else None
                ),
                "p2_implied_q975": (
                    float(r["outer_p2_implied_q975"]) if r["outer_p2_implied_q975"] != "" else None
                ),
                "t_half_med_h": float(r["T_half_O_med_h"]),
                "t_half_sigma_ln": float(r["T_half_O_sigma_ln"]),
                "t_half_implied_q025_h": float(r["T_half_O_implied_q025_h"]),
                "t_half_implied_q975_h": float(r["T_half_O_implied_q975_h"]),
                "rho_O": float(r["alpha_beta_Gy"]),
                "tau": float(r["hard_feasibility_threshold_tau"]),
            }
            if mf == "LKB":
                spec["TD50"] = float(r["TD50_Gy"])
                spec["m"] = float(r["m_val"])
                spec["n"] = float(r["n_val"])
            elif mf == "Logistic_Regression":
                spec["intercept"] = float(r["logistic_intercept"])
                spec["beta1"] = float(r["logistic_beta1"])
                spec["beta2"] = float(r["logistic_beta2"])
            else:
                raise ValueError(f"Unsupported model_family: {mf}")
            specs.append(spec)
    return specs


def assemble_full_joint_copula(
    k_organs: int,
    r_within: float,
    rho_cross: float,
    rho_repair: float,
) -> NDArray[np.float64]:
    """Build exact 4K x 4K analytical correlation matrix for prespecified outer copula."""
    dim = 4 * k_organs
    corr = np.zeros((dim, dim), dtype=np.float64)
    c_td_mn = float(np.sqrt(1.0 - rho_cross)) * r_within
    c_td_rep = float(np.sqrt(rho_cross * rho_repair))
    for o in range(k_organs):
        b = 4 * o
        corr[b : b + 4, b : b + 4] = np.array(
            [
                [1.0, c_td_mn, c_td_mn, c_td_rep],
                [c_td_mn, 1.0, r_within, 0.0],
                [c_td_mn, r_within, 1.0, 0.0],
                [c_td_rep, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        for o2 in range(o + 1, k_organs):
            b2 = 4 * o2
            corr[b, b2] = corr[b2, b] = rho_cross
            corr[b, b2 + 3] = corr[b2 + 3, b] = c_td_rep
            corr[b + 3, b2] = corr[b2, b + 3] = c_td_rep
            corr[b + 3, b2 + 3] = corr[b2 + 3, b + 3] = rho_repair
    return corr


def sample_latent_copula(
    n_samples: int,
    k_organs: int,
    r_within: float,
    rho_cross: float,
    rho_repair: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw (n_samples, 4*K) standard normal outer variates via Cholesky factorization."""
    corr = assemble_full_joint_copula(k_organs, r_within, rho_cross, rho_repair)
    chol = np.linalg.cholesky(corr)
    z_indep = rng.standard_normal((n_samples, 4 * k_organs))
    return z_indep @ chol.T, corr


def _transform_trunc_normal(
    z_vec: NDArray[np.float64],
    mean: float,
    sd: float,
    hard_min: float,
    hard_max: float,
) -> NDArray[np.float64]:
    """Exact inverse-CDF transform to TruncatedNormal(mean, sd; [hard_min, hard_max])."""
    if not (sd > 0.0 and hard_min < mean < hard_max):
        raise ValueError(f"Invalid truncnorm params: mean={mean}, sd={sd}, [{hard_min},{hard_max}]")
    a_b = (hard_min - mean) / sd
    b_b = (hard_max - mean) / sd
    u = np.clip(stats.norm.cdf(z_vec), 1e-12, 1.0 - 1e-12)
    return np.asarray(stats.truncnorm.ppf(u, a_b, b_b, loc=mean, scale=sd), dtype=np.float64)


def map_outer_epistemic_to_organs(
    z_outer: NDArray[np.float64],
    organ_specs: Sequence[Mapping[str, Any]] | Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Transform (R_outer, 4*K) latent normals into Level 1 population parameters."""
    if z_outer.shape[1] != 4 * len(organ_specs):
        raise ValueError(
            f"Expected {4 * len(organ_specs)} latent columns, got {z_outer.shape[1]}"
        )
    out: dict[str, dict[str, Any]] = {}
    for o, spec in enumerate(organ_specs):
        b = 4 * o
        z0, z1, z2, z3 = z_outer[:, b], z_outer[:, b + 1], z_outer[:, b + 2], z_outer[:, b + 3]
        t_half = np.asarray(
            np.exp(np.log(spec["t_half_med_h"]) + spec["t_half_sigma_ln"] * z3),
            dtype=np.float64,
        )
        if spec["model_family"] == "LKB":
            td50 = _transform_trunc_normal(
                z0, spec["TD50"], spec["p0_sd"], spec["p0_tmin"], spec["p0_tmax"]
            )
            m_val = _transform_trunc_normal(
                z1, spec["m"], spec["p1_sd"], spec["p1_tmin"], spec["p1_tmax"]
            )
            if spec["p2_mode"] == "FIXED_AT_MLE":
                n_val = np.full_like(z2, spec["n"])
            elif spec["p2_mode"] == "TRUNCATED_NORMAL":
                n_val = _transform_trunc_normal(
                    z2, spec["n"], spec["p2_sd"], spec["p2_tmin"], spec["p2_tmax"]
                )
            elif spec["p2_mode"] == "TRUNCATED_LOGNORMAL":
                # Source 95% CI estimates sigma_ln_n only; truncation uses hard support.
                ln_val = _transform_trunc_normal(
                    z2,
                    float(np.log(spec["n"])),
                    spec["p2_sd"],
                    float(np.log(spec["p2_tmin"])),
                    float(np.log(spec["p2_tmax"])),
                )
                n_val = np.asarray(np.exp(ln_val), dtype=np.float64)
            else:
                raise ValueError(f"Unexpected LKB p2_mode: {spec['p2_mode']}")
            out[spec["name"]] = {
                "TD50_pop": td50,
                "m_pop": m_val,
                "n_pop": n_val,
                "T_half_O_pop": t_half,
                "outer_param_source": spec["outer_param_source"],
            }
        elif spec["model_family"] == "Logistic_Regression":
            beta1 = _transform_trunc_normal(
                -z0, spec["beta1"], spec["p0_sd"], spec["p0_tmin"], spec["p0_tmax"]
            )
            beta2 = _transform_trunc_normal(
                -z1, spec["beta2"], spec["p1_sd"], spec["p1_tmin"], spec["p1_tmax"]
            )
            out[spec["name"]] = {
                "intercept_pop_fixed": np.full_like(z0, spec["intercept"]),
                "beta1_pop": beta1,
                "beta2_pop": beta2,
                "T_half_O_pop_eqd2_sens_only": t_half,
                "outer_param_source": spec["outer_param_source"],
            }
        else:
            raise ValueError(f"Unsupported model_family: {spec['model_family']}")
    return out


def sample_inner_patient_susceptibility(
    n_patients: int,
    organ_specs: Sequence[Mapping[str, Any]] | Sequence[dict[str, Any]],
    rho_pat: float,
    sigma_pat: float,
    sigma_logit: float,
    rng: np.random.Generator,
) -> tuple[dict[str, dict[str, NDArray[np.float64]]], NDArray[np.float64], NDArray[np.float64]]:
    """Sample Level 2 inner patient-level susceptibility random effects."""
    k_organs = len(organ_specs)
    g_pat = rng.standard_normal((n_patients, 1))
    eps = rng.standard_normal((n_patients, k_organs))
    z_pat = np.sqrt(rho_pat) * g_pat + np.sqrt(1.0 - rho_pat) * eps
    r_pat_analytic = np.full((k_organs, k_organs), rho_pat, dtype=np.float64)
    np.fill_diagonal(r_pat_analytic, 1.0)
    out: dict[str, dict[str, NDArray[np.float64]]] = {}
    for o, spec in enumerate(organ_specs):
        zo = z_pat[:, o]
        if spec["model_family"] == "LKB":
            out[spec["name"]] = {
                "td50_mult": np.asarray(np.exp(sigma_pat * zo), dtype=np.float64),
                "Z_pat": zo,
            }
        elif spec["model_family"] == "Logistic_Regression":
            out[spec["name"]] = {"logit_re": -sigma_logit * zo, "Z_pat": zo}
        else:
            raise ValueError(f"Unsupported model_family: {spec['model_family']}")
    return out, z_pat, r_pat_analytic
