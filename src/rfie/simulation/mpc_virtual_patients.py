"""Paired virtual patient generator & Phase 4B input lock verifier."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from rfie.calibration.bayesian_models import (
    _extract_direct_sf_arrays,
    _run_cluster_hmc,
    sample_site_posterior_draws,
)
from rfie.calibration.calibration_data import (
    load_in_vitro_calibration_records,
    split_direct_vs_derived_records,
)
from rfie.calibration.posterior_eval_cuda import _get_hnscc_n31_n47_indices
from rfie.config import MANIFEST_DIR, REPO_ROOT
from rfie.physics.ntcp_cuda import load_ntcp_registry_specs
from rfie.physics.objectives_cuda import CONFIG_SITE_MAP
from rfie.search.arm0_and_lens2 import _OPENKBP_OARS, OpenKbpHnsccCohort
from rfie.search.tier2_eval import _TIER_B_MAP
from rfie.stats.copula import load_ntcp_registry_specs as load_copula_specs
from rfie.stats.copula import sample_inner_patient_susceptibility

DEFAULT_PHASE4B_LOCK: Path = REPO_ROOT / "results" / "phase4" / "phase4b_input_lock.json"


@dataclass(frozen=True)
class PairedVirtualCohort:
    """Paired virtual patient cohort with latent kinetics, Level 2 REs, and CRN tox draws."""

    config_id: str
    site_id: str
    v_patients: int
    strata_n: np.ndarray          # [1] for OpenKBP, [3] for Tier B
    stratum_idx: np.ndarray       # [V] in {0} or {0,1,2}
    case_idx: np.ndarray          # [V] OpenKBP case index (or stratum index for Tier B)
    kinetics: dict[str, np.ndarray]
    organ_specs: list[dict[str, Any]]
    inner_re: dict[str, dict[str, np.ndarray]]
    z_tox_indep: np.ndarray       # [V, K_oars] N(0,1) CRN draws
    u_tox: np.ndarray             # [V, K_oars] correlated Gaussian-copula thresholds (rho=0.25)
    obs_noise_v_log: np.ndarray   # [V, 12] additive Student-t(df=4) log-volume noise
    obs_noise_h_logit: np.ndarray  # [V, 12] additive Student-t(df=4) logit-hypoxia noise
    mask_v: np.ndarray            # [V, 12] bool (10% MCAR missingness)
    mask_h: np.ndarray            # [V, 12] bool (10% MCAR missingness)


def slice_virtual_cohort(vp: PairedVirtualCohort, i0: int, i1: int) -> PairedVirtualCohort:
    """Slice a PairedVirtualCohort along patient axis [i0:i1] without altering RNG draws."""
    v_sub = int(i1 - i0)
    st_sub = vp.stratum_idx[i0:i1]
    if vp.strata_n.size == 1:
        strata_n_sub = np.array([v_sub], dtype=np.int64)
    else:
        strata_n_sub = np.array([int(np.sum(st_sub == s)) for s in range(vp.strata_n.size)], dtype=np.int64)  # noqa: E501
    return PairedVirtualCohort(
        config_id=vp.config_id,
        site_id=vp.site_id,
        v_patients=v_sub,
        strata_n=strata_n_sub,
        stratum_idx=st_sub,
        case_idx=vp.case_idx[i0:i1],
        kinetics={k: arr[i0:i1] for k, arr in vp.kinetics.items()},
        organ_specs=vp.organ_specs,
        inner_re={o: {p: arr[i0:i1] for p, arr in d.items()} for o, d in vp.inner_re.items()},
        z_tox_indep=vp.z_tox_indep[i0:i1],
        u_tox=vp.u_tox[i0:i1],
        obs_noise_v_log=vp.obs_noise_v_log[i0:i1],
        obs_noise_h_logit=vp.obs_noise_h_logit[i0:i1],
        mask_v=vp.mask_v[i0:i1],
        mask_h=vp.mask_h[i0:i1],
    )


def correlated_copula_uniforms(z_indep: np.ndarray, rho_event: float) -> np.ndarray:
    """Map [V, K] independent N(0,1) draws to Gaussian-copula U(0,1) with corr rho_event."""
    k = int(z_indep.shape[1])
    if k <= 1 or rho_event <= 0.0:
        return np.asarray(stats.norm.cdf(z_indep), dtype=np.float64)
    cov = np.full((k, k), float(rho_event), dtype=np.float64)
    np.fill_diagonal(cov, 1.0)
    chol = np.linalg.cholesky(cov)
    w = z_indep @ chol.T
    return np.asarray(stats.norm.cdf(w), dtype=np.float64)


_BINARY_EXTENSIONS = frozenset({".npz", ".parquet", ".png", ".zip", ".pt", ".npy"})
_TEXT_EXTENSIONS = frozenset({".json", ".csv", ".md", ".txt", ".yaml", ".yml", ".toml", ".py"})


def _artifact_sha256(path: Path) -> str:
    """Compute raw-byte SHA-256 for binary artifacts and canonical LF SHA-256 for text."""
    raw = path.read_bytes()
    suf = path.suffix.lower()
    if suf not in _BINARY_EXTENSIONS and suf in _TEXT_EXTENSIONS:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def load_and_verify_phase4b_lock(
    lock_path: Path | None = None, *, smoke: bool = False
) -> dict[str, Any]:
    """Verify all consumed Phase 4A/manifest SHA-256 hashes against phase4b_input_lock.json."""
    lp = lock_path or DEFAULT_PHASE4B_LOCK
    if not lp.is_file():
        raise RuntimeError(f"Missing Phase 4B input lock: {lp}")
    lock = dict(json.loads(lp.read_text(encoding="utf-8")))
    for k, meta in lock["consumed_inputs"].items():
        if smoke and k == "phase4a_stacked_posterior_draws_npz":
            continue
        p = REPO_ROOT / str(meta["relpath"])
        if not p.is_file():
            raise RuntimeError(f"Missing Phase 4B consumed input {k}: {p}")
        sha = _artifact_sha256(p)
        if sha != str(meta["sha256"]):
            raise RuntimeError(f"Phase 4B SHA-256 mismatch for {k}: {sha} != {meta['sha256']}")
    return lock


def get_phase4b_posterior_draws(
    *,
    n_draws: int = 1000,
    seed: int = 4202,
    npz_path: Path | None = None,
    lock: dict[str, Any] | None = None,
    smoke: bool = False,
    meta_out: dict[str, Any] | None = None,
) -> np.ndarray:
    """Load Phase 4A experiment-clustered stacked posterior draws (or clustered smoke)."""
    target_npz = npz_path or (
        REPO_ROOT / "results" / "phase4" / "phase4a_stacked_posterior_draws.npz"
    )
    if not smoke:
        if not target_npz.is_file():
            raise FileNotFoundError(
                f"Missing Phase 4A stacked posterior NPZ: {target_npz}"
            )
        if lock is not None:
            exp = lock.get("consumed_inputs", {}).get("phase4a_stacked_posterior_draws_npz")
            if exp is not None:
                sha = hashlib.sha256(target_npz.read_bytes()).hexdigest()
                if sha != str(exp["sha256"]):
                    raise RuntimeError(
                        f"Phase 4A stacked posterior SHA-256 mismatch: {sha} != {exp['sha256']}"
                    )
        with np.load(target_npz, allow_pickle=False) as zf:
            draws_all = np.asarray(zf["draws_set_b"], dtype=np.float64)
            m_idx = np.asarray(zf["model_index"], dtype=np.int64)
            m_names = [str(x) for x in zf["model_names"].tolist()]
            w_vec = np.asarray(zf["stacking_weights"], dtype=np.float64)
        rng = np.random.default_rng(seed)
        sel = rng.choice(draws_all.shape[0], size=n_draws, replace=(n_draws > draws_all.shape[0]))
        if meta_out is not None:
            counts = {
                nm: int(np.sum(m_idx[sel] == i)) for i, nm in enumerate(m_names)
            }
            meta_out.update({
                "posterior_provenance": "PHASE4A_EXPERIMENT_CLUSTERED_STACKED_POSTERIOR",
                "provisional_site_priors_separated": True,
                "model_draw_counts": counts,
                "stacking_weights": {
                    nm: round(float(w_vec[i]), 6) for i, nm in enumerate(m_names)
                },
            })
        return draws_all[sel]

    _, recs = load_in_vitro_calibration_records()
    direct_recs, _ = split_direct_vs_derived_records(recs)
    d_all, y_all, c_all, _ = _extract_direct_sf_arrays(direct_recs[:240])
    d_lq, _ = _run_cluster_hmc("LQ", d_all, y_all, c_all, seed=seed, n_draws=max(8, n_draws // 4))
    d_usc, _ = _run_cluster_hmc("USC", d_all, y_all, c_all, seed=seed + 2, n_draws=n_draws)
    n_lq = max(4, n_draws // 4)
    n_usc = n_draws - n_lq
    rng = np.random.default_rng(seed)
    comb = np.concatenate([d_lq[:n_lq], d_usc[:n_usc]], axis=0)
    perm = rng.permutation(comb.shape[0])
    if meta_out is not None:
        meta_out.update({
            "posterior_provenance": "PHASE4A_EXPERIMENT_CLUSTERED_STACKED_POSTERIOR_SMOKE",
            "provisional_site_priors_separated": True,
            "model_draw_counts": {"LQ": n_lq, "LQL": 0, "USC": n_usc, "IndRep": 0},
            "stacking_weights": {"LQ": 0.25, "LQL": 0.0, "USC": 0.75, "IndRep": 0.0},
        })
    return comb[perm]


def get_config_organ_specs(config_id: str) -> list[dict[str, Any]]:
    """Return exact copula organ specs for a single non-pooled config."""
    site_id = CONFIG_SITE_MAP[config_id]
    all_sp = { (s["site_id"], s["organ_id"]): s for s in load_copula_specs(MANIFEST_DIR / "clinical_ntcp_registry.csv") }  # noqa: E501
    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        oids = list(_OPENKBP_OARS)
        if config_id == "1B_HNSCC_Hybrid":
            oids.append("swallowing_spcm_sgl")
        return [dict(all_sp[(site_id, o)]) for o in oids]
    return [dict(all_sp[(site_id, o)], tb_key=tb_k) for o, tb_k in _TIER_B_MAP[config_id]]


def _scaled_tier_b_strata(v_patients: int) -> np.ndarray:
    base = np.array([667.0, 668.0, 665.0], dtype=np.float64) / 2000.0
    raw = np.floor(base * v_patients).astype(np.int64)
    rem = int(v_patients - np.sum(raw))
    for i in range(rem):
        raw[i % 3] += 1
    return raw


def generate_paired_virtual_cohort(
    config_id: str,
    v_patients: int,
    posterior_draws: np.ndarray,
    *,
    seed: int,
    sigma_obs: float = 0.12,
    sigma_h: float = 0.35,
    student_t_df: float = 4.0,
    mcar_rate: float = 0.10,
    rho_event: float = 0.25,
    rho_pat: float = 0.25,
    sigma_pat: float = 0.08,
    sigma_logit: float = 0.40,
    n_openkbp_eligible: int = 31,
    cohort: OpenKbpHnsccCohort | None = None,
) -> PairedVirtualCohort:
    """Generate paired virtual cohort with Level 2 REs & common random numbers."""
    rng = np.random.default_rng(seed)
    site_id = CONFIG_SITE_MAP[config_id]
    kin = sample_site_posterior_draws(site_id, posterior_draws, seed=seed + 1, n_draws=v_patients)
    organ_specs = get_config_organ_specs(config_id)
    inner_re, _, _ = sample_inner_patient_susceptibility(
        v_patients, organ_specs, rho_pat=rho_pat, sigma_pat=sigma_pat,
        sigma_logit=sigma_logit, rng=rng,
    )
    if config_id in ("1A_HNSCC_Pure", "1B_HNSCC_Hybrid"):
        if cohort is not None:
            specs = {(s.site_id, s.organ_id): s for s in load_ntcp_registry_specs()}
            idx31_t, _ = _get_hnscc_n31_n47_indices(
                cohort, specs, cohort.s_by_oar["spinal_cord"].device
            )
            pool_idx = idx31_t.cpu().numpy().astype(np.int64)
            case_idx = pool_idx[rng.integers(0, len(pool_idx), size=v_patients)]
        else:
            case_idx = rng.integers(0, max(n_openkbp_eligible, 1), size=v_patients, dtype=np.int64)
        strata_n = np.array([v_patients], dtype=np.int64)
        stratum_idx = np.zeros(v_patients, dtype=np.int64)
    else:
        strata_n = _scaled_tier_b_strata(v_patients)
        stratum_idx = np.concatenate([
            np.full(int(strata_n[0]), 0, dtype=np.int64),
            np.full(int(strata_n[1]), 1, dtype=np.int64),
            np.full(int(strata_n[2]), 2, dtype=np.int64),
        ])
        case_idx = stratum_idx.copy()

    z_tox_indep = rng.standard_normal((v_patients, len(organ_specs)))
    u_tox = correlated_copula_uniforms(z_tox_indep, rho_event=rho_event)
    obs_noise_v_log = sigma_obs * rng.standard_t(student_t_df, size=(v_patients, 12))
    obs_noise_h_logit = sigma_h * rng.standard_t(student_t_df, size=(v_patients, 12))
    mask_v = rng.random((v_patients, 12)) >= mcar_rate
    mask_h = rng.random((v_patients, 12)) >= mcar_rate
    return PairedVirtualCohort(
        config_id=config_id, site_id=site_id, v_patients=v_patients,
        strata_n=strata_n, stratum_idx=stratum_idx, case_idx=case_idx,
        kinetics=kin, organ_specs=organ_specs, inner_re=inner_re,
        z_tox_indep=z_tox_indep, u_tox=u_tox,
        obs_noise_v_log=obs_noise_v_log, obs_noise_h_logit=obs_noise_h_logit,
        mask_v=mask_v, mask_h=mask_h,
    )
