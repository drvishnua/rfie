"""
RFIE Protocol v3.4.9a — Complete 16-Row Prespecified Two-Level NTCP Sensitivity Framework
========================================================================================
EXPLICIT MODELLING DISCLOSURE (NOT A FITTED JOINT POSTERIOR DISTRIBUTION):
Strictly separates population-level parameter uncertainty (Level 1, shared across all V
patients in outer replicate r) from provisional patient-level susceptibility (Level 2):

1. LEVEL 1 — OUTER EPISTEMIC POPULATION-PARAMETER SENSITIVITY:
   Every one of the 16 rows in `manifests/clinical_ntcp_registry.csv` carries complete
   frozen numeric transformation fields:
   - `outer_param_source`: `PUBLISHED_95CI` (6 rows), `PUBLISHED_SD_1D_68PCT_INTERVAL` (1 row: Rancati 2010), and `PROVISIONAL_CV_ASSUMPTION` (9 rows).
     Data-dictionary note: `PUBLISHED_95CI` applies to each row's active modeled parameters (`TD50`, `m` for contralateral parotid where `n=1.0 FIXED_AT_MLE`; `beta1`, `beta2` for logistic models where `p2` is `UNUSED_LOGISTIC`).
   - Distributions are explicitly MLE-centered, CI-/SD-/CV-width-informed truncated sensitivity approximations
     (NOT exact reproductions of asymmetric published CIs); analytical and empirical implied 2.5th/97.5th
     percentiles are archived for every mapped parameter.
   - `outer_p0_sd`, `outer_p0_trunc_min`, `outer_p0_trunc_max` (LKB TD50 [Gy] or Logistic beta1 [Gy^-1]).
   - `outer_p1_sd`, `outer_p1_trunc_min`, `outer_p1_trunc_max` (LKB m or Logistic beta2).
   - `outer_p2_mode` (`TRUNCATED_NORMAL`, `TRUNCATED_LOGNORMAL` for Belderbos n, `FIXED_AT_MLE` for Parotid n=1.0, or `UNUSED_LOGISTIC`),
     plus `outer_p2_sd`, `outer_p2_trunc_min`, `outer_p2_trunc_max`.
   - Separately specified lognormal repair half-time assumptions: `T_half_O_med_h`, `T_half_O_sigma_ln`
     (NOT derived from published NTCP coefficient confidence intervals).
   - Prespecified 4K x 4K copula sensitivity scenarios (NOT empirically estimated from patient data).

2. LEVEL 2 — INNER PATIENT-LEVEL INTRINSIC SUSCEPTIBILITY (`PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`):
   - Independent of population CIs/CVs: Z_{pat,o,v} = sqrt(rho_pat)*G_{pat,v} + sqrt(1-rho_pat)*eps_{o,v}.
   - LKB organs: multiplicative TD50 shift TD50_{o,v} = TD50_o^pop * exp(sigma_pat * Z_{pat,o,v})
     (sigma_pat = 0.08 primary, swept {0.0, 0.08, 0.15}; m_pop, n_pop shared).
   - Logistic organs: sign-coherent RANDOM INTERCEPT ONLY (-sigma_logit * Z_{pat,o,v};
     sigma_logit = 0.40 primary, swept {0.0, 0.40, 0.80}; ZERO unsupported random slopes).
"""
import csv
import numpy as np
from scipy import stats


def load_ntcp_registry_specs(csv_path):
    """Load all 16 organ specs with complete numeric outer-uncertainty fields directly from CSV."""
    specs = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mf = r["model_family"]
            key = f"{r['site_id']}__{r['organ_id']}"
            spec = {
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
                "p2_implied_q025": float(r["outer_p2_implied_q025"]) if r["outer_p2_implied_q025"] != "" else None,
                "p2_implied_q975": float(r["outer_p2_implied_q975"]) if r["outer_p2_implied_q975"] != "" else None,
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


def assemble_full_joint_copula(K, r_within, rho_cross, rho_repair):
    """Exact 4K x 4K analytical correlation matrix for prespecified outer copula scenario."""
    dim = 4 * K
    R = np.zeros((dim, dim), dtype=np.float64)
    c_td_mn = np.sqrt(1.0 - rho_cross) * r_within
    c_td_rep = np.sqrt(rho_cross * rho_repair)
    for o in range(K):
        b = 4 * o
        R[b:b + 4, b:b + 4] = np.array([
            [1.0,      c_td_mn,  c_td_mn,  c_td_rep],
            [c_td_mn,  1.0,      r_within, 0.0],
            [c_td_mn,  r_within, 1.0,      0.0],
            [c_td_rep, 0.0,      0.0,      1.0],
        ])
        for o2 in range(o + 1, K):
            b2 = 4 * o2
            R[b, b2] = R[b2, b] = rho_cross
            R[b, b2 + 3] = R[b2 + 3, b] = c_td_rep
            R[b + 3, b2] = R[b2, b + 3] = c_td_rep
            R[b + 3, b2 + 3] = R[b2 + 3, b + 3] = rho_repair
    return R


def sample_latent_copula(n_samples, K, r_within, rho_cross, rho_repair, rng):
    """Draw (n_samples, 4*K) standard normal outer variates via Cholesky factorization."""
    R = assemble_full_joint_copula(K, r_within, rho_cross, rho_repair)
    L = np.linalg.cholesky(R)
    Z_indep = rng.standard_normal((n_samples, 4 * K))
    return Z_indep @ L.T, R


def _transform_trunc_normal(z_vec, mean, sd, hard_min, hard_max):
    """Exact inverse-CDF transform to TruncatedNormal(mean, sd; [hard_min, hard_max])."""
    assert sd > 0.0 and hard_min < mean < hard_max, f"Invalid truncnorm params: mean={mean}, sd={sd}, [{hard_min},{hard_max}]"
    a_b = (hard_min - mean) / sd
    b_b = (hard_max - mean) / sd
    u = np.clip(stats.norm.cdf(z_vec), 1e-12, 1.0 - 1e-12)
    return stats.truncnorm.ppf(u, a_b, b_b, loc=mean, scale=sd)


def map_outer_epistemic_to_organs(Z_outer, organ_specs):
    """Transform (R_outer, 4*K) latent normals into Level 1 population parameters for ANY subset of registry specs."""
    assert Z_outer.shape[1] == 4 * len(organ_specs)
    out = {}
    for o, spec in enumerate(organ_specs):
        b = 4 * o
        z0, z1, z2, z3 = Z_outer[:, b], Z_outer[:, b + 1], Z_outer[:, b + 2], Z_outer[:, b + 3]
        t_half = np.exp(np.log(spec["t_half_med_h"]) + spec["t_half_sigma_ln"] * z3)
        if spec["model_family"] == "LKB":
            td50 = _transform_trunc_normal(z0, spec["TD50"], spec["p0_sd"], spec["p0_tmin"], spec["p0_tmax"])
            m_val = _transform_trunc_normal(z1, spec["m"], spec["p1_sd"], spec["p1_tmin"], spec["p1_tmax"])
            if spec["p2_mode"] == "FIXED_AT_MLE":
                n_val = np.full_like(z2, spec["n"])
            elif spec["p2_mode"] == "TRUNCATED_NORMAL":
                n_val = _transform_trunc_normal(z2, spec["n"], spec["p2_sd"], spec["p2_tmin"], spec["p2_tmax"])
            elif spec["p2_mode"] == "TRUNCATED_LOGNORMAL":
                # Asymmetric right-skewed published source CI (e.g., Belderbos n=0.69, source 95% CI [0.18, 6.30]
                # used strictly to estimate sigma_ln_n=0.906993; actual hard support [0.05, 10.0], NOT [0.18, 6.30]):
                # Truncated normal in log-space centered at ln(MLE) so median stays at published MLE!
                ln_val = _transform_trunc_normal(
                    z2, np.log(spec["n"]), spec["p2_sd"], np.log(spec["p2_tmin"]), np.log(spec["p2_tmax"])
                )
                n_val = np.exp(ln_val)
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
            beta1 = _transform_trunc_normal(-z0, spec["beta1"], spec["p0_sd"], spec["p0_tmin"], spec["p0_tmax"])
            beta2 = _transform_trunc_normal(-z1, spec["beta2"], spec["p1_sd"], spec["p1_tmin"], spec["p1_tmax"])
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


def sample_inner_patient_susceptibility(n_patients, organ_specs, rho_pat, sigma_pat, sigma_logit, rng):
    """Level 2 Inner Patient-Level Susceptibility Random Effects (provisional assumptions, NOT from CIs)."""
    K = len(organ_specs)
    G_pat = rng.standard_normal((n_patients, 1))
    eps = rng.standard_normal((n_patients, K))
    Z_pat = np.sqrt(rho_pat) * G_pat + np.sqrt(1.0 - rho_pat) * eps
    R_pat_analytic = np.full((K, K), rho_pat, dtype=np.float64)
    np.fill_diagonal(R_pat_analytic, 1.0)
    out = {}
    for o, spec in enumerate(organ_specs):
        zo = Z_pat[:, o]
        if spec["model_family"] == "LKB":
            out[spec["name"]] = {"td50_mult": np.exp(sigma_pat * zo), "Z_pat": zo}
        elif spec["model_family"] == "Logistic_Regression":
            out[spec["name"]] = {"logit_re": -sigma_logit * zo, "Z_pat": zo}
        else:
            raise ValueError(f"Unsupported model_family: {spec['model_family']}")
    return out, Z_pat, R_pat_analytic
