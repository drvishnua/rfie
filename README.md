# Radiobiological Fractionation Intelligence Engine (RFIE)

**RFIE** (Protocol v3.4.9a; sealed post-remediation state `39b98ec`) is an *in silico* computational radiobiology engine supporting the manuscript *"Revisiting a Century of Uniform Daily Fractionation: Temporally Modulated and Biologically Adaptive Radiotherapy Schedules Across Four Solid Tumours"* across six strictly non-pooled clinical configurations (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`, `3_PROSTATE`, `4_GBM`) and three experimental lenses (Pareto multi-objective optimization, constant tumour-BED Lens 2 H2b, and dynamic iso-effect Lens 3), followed by experiment-clustered Bayesian survival calibration (Set A/B) and paired virtual-patient adaptive simulation (H4).

> **STRICT NON-CLINICAL RESEARCH-ONLY DISCLAIMER**
> RFIE is an *in silico*, hypothesis-generating computational study. No patient clinical trial or IRB data are used. All generated schedules, NTCP/TCP estimates, and adaptive control outputs are strictly computational research candidates. **Nothing in this repository is validated, approved, or intended for clinical decision-making, treatment planning, or patient care.**

## Mandatory Scientific Qualifications (Protocol v3.4.9a)

- **Two-Level NTCP Sensitivity Framing:** Level 1 outer copula scenarios (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16` rows) are explicitly tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`, and Level 2 inner patient heterogeneity (`sigma_pat = 0.08`, `sigma_logit = 0.40`, `rho_pat = 0.25`) is explicitly tagged `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`.
- **Set A / Set B Posterior Evaluation:** Set A (`N = 2,400`) and Set B (`N = 3,000`) are independent MCMC draws from the same experiment-clustered *in vitro* posterior (`2,853` direct-SF records; `0` derived $\alpha/\beta$ pooled; Yao cluster stacking `USC 79.7% / LQ 20.3%`, `rank_split_rhat_max <= 1.003`, `0` divergences), **not** external clinical validation.
- **H4 Adaptive Simulation Error Control & Site Outcomes:** `"Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4"`. In paired simulation (`V >= 2,000`), `1A_HNSCC_Pure` (`9.73%` vs `14.03%`, `+0.218`) and `3_PROSTATE` (`3.80%`, `+0.174`) passed safety and efficacy, and `4_GBM` passed safety-only (`0.05%`); `2A_NSCLC_Belderbos_RT` (`model_conditional_cross_cohort_extrapolation`) was safety-vetoed at `12.75% > 10%`, so global 4-site safety and 3-site efficacy families did not pass uniformly. `2B_NSCLC_Huang_CRT` (`tau = 0.55`, `UNATTAINABLE_BASELINE_GT_5PCT` `16.38% > 5%`) and `1B_HNSCC_Hybrid` (`16.89% > 10%`) are exploratory; `OSF_Deviation_002` isolates `N = 31` matched OpenKBP primary from `N = 47` and `N = 167` 3-OAR sensitivities; `R = 50` secondary outer sensitivity cannot alter primary MLE decisions.

## Preregistration Lock & License Isolation

- **OSF Registration:** <https://osf.io/b7nwa/> ([`preregistration_lock/`](preregistration_lock/), [`docs/PREREGISTRATION_LOCK.md`](docs/PREREGISTRATION_LOCK.md))
- **Manifests:** 5 of 6 active manifests in [`manifests/`](manifests/) are byte-identical (canonical LF) to `preregistration_lock/manifests/`; `manifests/openkbp_release_manifest.json` carries [`OSF_Deviation_001`](audits/OSF_Deviation_001_OpenKBP_Nmin.md) (`preregistered_min_eligible_required: 100` preserved alongside `effective_min_eligible_required: 78`).
- **MIT vs GPL-3.0 Isolation:** Core package (`src/rfie/`) is **MIT-licensed** ([`LICENSE`](LICENSE)). Zero GPL-3.0 code from `anqif/opt_frac` (`@2798c60`) is copied, imported, or linked inside `src/rfie/`; Gate 9 runs strictly in an external sibling subprocess directory.

## Hardware Envelope & Phase-by-Phase Reproduction

Tested on Windows 11, Python 3.14, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, peak VRAM `2.72 GB` across all phases, `< 4.5 GB` cap):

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

# Automated Manuscript Consistency Check (NOT a substitute for peer review)
python scripts/verify_green_journal_bundle.py
python scripts/export_green_journal_docx.py
ruff check src tests scripts
mypy src tests scripts
pytest -v
```
