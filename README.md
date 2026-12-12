# Radiobiological Fractionation Intelligence Engine (RFIE)

**RFIE** (Protocol v3.4.9a) is an *in silico* computational radiobiology engine investigating non-uniform temporal radiotherapy fractionation across six strictly non-pooled clinical configurations (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`, `3_PROSTATE`, `4_GBM`) and three experimental lenses (Pareto multi-objective optimization, constant tumour-BED Lens 2 H2b, and dynamic iso-TCP Lens 3), followed by Bayesian survival calibration (Set A/B) and closed-loop causal particle-filter adaptive MPC (H4).

> **STRICT NON-CLINICAL RESEARCH-ONLY DISCLAIMER**
> RFIE is an *in silico*, hypothesis-generating computational study. No patient clinical trial or IRB data are used. All generated schedules, NTCP/TCP estimates, and adaptive control outputs are strictly computational research candidates. **Nothing in this repository is validated, approved, or intended for clinical decision-making, treatment planning, or patient care.**

## Mandatory Scientific Qualifications (Protocol v3.4.9a)

- **Two-Level NTCP Sensitivity Framing:** Level 1 outer copula scenarios (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16` rows) are explicitly tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`, and Level 2 inner patient heterogeneity (`sigma_pat = 0.08`, `sigma_logit = 0.40`, `rho_pat = 0.25`) is explicitly tagged `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`.
- **Set A / Set B Posterior Evaluation:** Set A and Set B are independent MCMC draws from the same fitted *in vitro* posterior (`n = 3,133` strict photon records; `LQ`, `LQL`, `USC`, `IndRep` with `G_eff` approximation flagged on LQL/USC/IndRep), **not** external clinical validation.
- **H4 Adaptive MPC Error Control & Cohort Boundaries:** `"Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4"`. `2A_NSCLC_Belderbos_RT` carries `model_conditional_cross_cohort_extrapolation` vs KROG 09-03; `2B_NSCLC_Huang_CRT` uses physical mean-dose CRT esophagitis with analyst-selected `tau = 0.55` and exhibits `UNATTAINABLE_BASELINE_GT_5PCT` (`16.38% > 5%`) on `W_95/5`; `3_PROSTATE` has `M_s` empty; `4_GBM` is safety-only in primary H4; `OSF_Deviation_002` isolates `N = 31` matched OpenKBP primary from `N = 47` and `N = 167` 3-OAR sensitivities; `R = 50` secondary outer sensitivity cannot alter primary MLE decisions.

## Preregistration Lock & License Isolation

- **OSF Registration:** <https://osf.io/b7nwa/> ([`preregistration_lock/`](preregistration_lock/), [`docs/PREREGISTRATION_LOCK.md`](docs/PREREGISTRATION_LOCK.md))
- **Manifests:** 5 of 6 active manifests in [`manifests/`](manifests/) are byte-identical (canonical LF) to `preregistration_lock/manifests/`; `manifests/openkbp_release_manifest.json` carries [`OSF_Deviation_001`](audits/OSF_Deviation_001_OpenKBP_Nmin.md) (`preregistered_min_eligible_required: 100` preserved alongside `effective_min_eligible_required: 78`).
- **MIT vs GPL-3.0 Isolation:** Core package (`src/rfie/`) is **MIT-licensed** ([`LICENSE`](LICENSE)). Zero GPL-3.0 code from `anqif/opt_frac` (`@2798c60`) is copied, imported, or linked inside `src/rfie/`; Gate 9 runs strictly in an external sibling subprocess directory.

## Hardware Envelope & Phase-by-Phase Reproduction

Tested on Windows 11, Python 3.14, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, peak VRAM `< 1.2 GB` across all phases, `< 4.5 GB` cap):

```bash
# Phase 0-3 verification & checkpoint audit
python scripts/verify_checkpoint_audit.py
python scripts/run_phase3_step1_tier1.py
python scripts/run_phase3_step2_tier2.py

# Phase 4A & 4B
python scripts/run_phase4a_calibration_and_h1.py
python scripts/run_phase4b_h4_adaptive_mpc.py

# Phase 5 sensitivity audits & publication figures
python scripts/run_phase5_sensitivity_and_viz.py

# Phase 6 release, manuscript tables, & automated number verification
python scripts/build_manuscript_tables.py
python scripts/verify_release_reproducibility.py
python scripts/verify_manuscript_numbers.py
ruff check src tests scripts
mypy src tests scripts
pytest -v
```
