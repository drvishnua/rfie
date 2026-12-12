# Non-Uniform Temporal Radiotherapy Fractionation Across Six Non-Pooled Clinical Configurations: A Preregistered *In Silico* Study Using the Radiobiological Fractionation Intelligence Engine (RFIE v3.4.9a)

**Authors:** Vishnu Alagarsamy, MD (ORCID: `0009-0006-1420-9042`), Yuvalakshmi Ilango, MD

> **Strict Non-Clinical Research-Only Disclaimer:** RFIE is an *in silico*, strictly hypothesis-generating computational study. No patient clinical trial or IRB data are used. Nothing in this manuscript or its accompanying software repository constitutes clinical treatment advice or is validated, approved, or intended for clinical decision-making, treatment planning, or patient care.

---

## Abstract

**Background and Purpose:** Standard radiotherapy delivers uniform daily fractions, which may be suboptimal when tumour repopulation, hypoxia, and normal-tissue sublethal damage repair operate on distinct timescales. Under preregistered OSF Protocol v3.4.9a (`https://osf.io/b7nwa/`), we evaluated non-uniform temporal fractionation across six strictly non-pooled clinical configurations (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`, `3_PROSTATE`, and `4_GBM`).

**Methods:** Using a GPU-accelerated Markovian Lea-Catcheside repair kernel and a hybrid impulse-ODE tumour model, we executed Tier 1 template enumeration (`282,320` schedules) and Tier 2 NSGA-III / MAP-Elites optimization (`<= 8.0 Gy/fx` primary domain; `> 8.0 Gy/fx` exploratory) across three experimental lenses: Pareto optimization (Lens 1), constant tumour-BED finite-duration crossover (Lens 2, H2b), and dynamic iso-TCP dose reduction (Lens 3). Bayesian survival calibration (`LQ`, `LQL`, `USC`, `IndRep`) was performed on `3,133` strict photon *in vitro* records using Protocol A chronological splits (`643` dated records, `1972–2022`) and Protocol C grouped CV, with independent Set A (`n = 1,000`) locking and Set B (`n = 1,000–3,000`) testing for H1b/H1a. Closed-loop causal particle-filter adaptive model predictive control (MPC; `N_particles = 256`, weekly noisy `V_obs`, `sigma_obs = 0.12`) was evaluated in Hypothesis H4 across blinded-pilot-sized virtual cohorts (`V_site = 2,000–5,000`).

**Results:** All MCMC chains converged (`split_rhat_max = 1.003` Set A, `1.0013` Set B; `ess_min = 1,825.2` Set A, `1,947.8` Set B; all Set B `MCSE <= 0.008765 <= 0.010`). In Set B, strict H1a non-worsening dominance was confirmed on `1A_HNSCC_Pure` (`p_setB_h1a_union = 1.0`, `MCSE = 0.0`) and `1B_HNSCC_Hybrid` (`p_setB_h1a_union = 0.992`, `MCSE = 0.002817`), while H1b single-champion non-worsening was `0.0` (`NOT_CONFIRMED`) despite large expected `ΔP+_indep` (`+0.151296` to `+0.518413`) and `tau_O`-only probabilities up to `0.999`. In H4 adaptive MPC, all four primary safety sites passed one-sided Holm (`alpha = 0.025`): `2A_NSCLC_Belderbos_RT` (`V = 3,809`, `log10(p_IUT) = -10.6793`, `hat_p_comp_mpc = 0.071410` vs `0.158834`), `3_PROSTATE` (`V = 2,000`, `log10(p_IUT) = -9.4137`, `M_s` empty), `1A_HNSCC_Pure` (`V = 2,738`, `log10(p_IUT) = -7.1400`, `hat_p_comp_mpc = 0.067933` vs `0.145362`), and `4_GBM` (`V = 2,000`, `log10(p_IUT) = -5.4579`, safety-only). Confirmatory paired Wilcoxon efficacy (`alpha = 0.05` Holm) was confirmed on `3_PROSTATE` (`median ΔP+ = +0.098525`, `p = 0.0`) and `1A_HNSCC_Pure` (`median ΔP+ = +0.063455`, `p = 8.91e-49`), and not confirmed on `2A_NSCLC_Belderbos_RT` (`p = 0.229059`).

**Conclusions:** Non-uniform open-loop schedules and causal particle-filter adaptive MPC achieve substantial *in silico* therapeutic-window gains while maintaining strict normal-tissue safety in HNSCC and prostate configurations. Clinical translation requires prospective biological and clinical validation.

---

## 1. Introduction

Conventional external-beam radiotherapy delivers equal doses on a fixed weekday cadence. However, tumour cell radiosensitivity, hypoxia-mediated radioresistance, accelerated repopulation (`T_k`), and normal-tissue sublethal damage repair (`T_half_O`) introduce nonlinear temporal trade-offs. The Radiobiological Fractionation Intelligence Engine (RFIE) was preregistered on the Open Science Framework (`https://osf.io/b7nwa/`, Protocol v3.4.9a) to test whether non-uniform open-loop schedules (H1a, H1b, H2a, H2b) and closed-loop noisy adaptive control (H4) improve the joint tumour control / normal-tissue complication probability (`P+_indep`) across six strictly non-pooled clinical configurations (**Table 1**).

---

## 2. Methods

### 2.1 Non-Pooled Clinical Configurations & Two-Level NTCP Sensitivity Framework
Six clinical configurations were modeled without cross-cohort pooling (**Table 1**): `1A_HNSCC_Pure` (matched `N = 31` complete-contour OpenKBP cases per `OSF_Deviation_002`, with `N = 47` infeasible and `N = 167` 3-OAR sensitivity cohorts analyzed strictly separately), `1B_HNSCC_Hybrid` (adding Christianen et al. dysphagia), `2A_NSCLC_Belderbos_RT` (non-concurrent Belderbos et al. 2005 esophagitis, explicitly tagged `model_conditional_cross_cohort_extrapolation` when compared against concurrent CRT), `2B_NSCLC_Huang_CRT` (physical mean-dose CRT esophagitis with analyst-selected `tau = 0.55`), `3_PROSTATE` (`M_s` serial CNS set empty), and `4_GBM` (safety-only in primary H4).

The 16-row NTCP registry (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16`) separates Level 1 outer epistemic sensitivity (`PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`) from Level 2 inner patient-level heterogeneity (`PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`: `sigma_pat = 0.08`, `sigma_logit = 0.40`, `rho_pat = 0.25`).

### 2.2 GPU Physics Core & Three-Lens Optimization (Phases 2–3)
Tumour kinetics were simulated via a fused NVRTC FP64 CUDA hybrid impulse-ODE (`N_S, N_R, N_H, N_D`, `K_cap = 10 * N_0`) coupled to an exact `O(n)` Markovian Lea-Catcheside repair kernel. Phase 3 executed Tier 1 template enumeration (`282,320` schedules) and Tier 2 NSGA-III / MAP-Elites optimization (`<= 8.0 Gy/fx` primary domain; `> 8.0 Gy/fx` exploratory) alongside Lens 2 H2b finite-duration crossover and Lens 3 dynamic iso-TCP reduction (**Table 2**, **Figures 1–2**).

### 2.3 Bayesian Survival Calibration & Set A / Set B H1 Evaluation (Phase 4A)
Four survival kernels (`LQ`, `LQL`, `USC`, `IndRep` — with `uses_geff_approximation = True` flagged on `LQL`, `USC`, and `IndRep`) were fitted to `3,133` strict photon *in vitro* records (`PIDE`, `STOREDB`, `CLARIFi`, `Matsui 2019`). Protocol A used expanding-window chronological splits (`643` dated records spanning `1972–2022`; `2,490` records without publication year excluded), and Protocol C used grouped CV (`5` folds, `C1_C2_EXPERIMENT_AND_DOI_ONLY` fallback after tripartite hub `0.508458 > 0.25`, yielding `638` components). Yao (2018) stacking assigned weight `1.0` to `IndRep` (`elpd_proto_c = -0.8976` vs `LQ = -0.9005`). Set A (`n = 1,000`) locked `S*_champ` and `K_eff = 5` H1a candidates; Set B (`n = 1,000–3,000`) evaluated H1b/H1a once (**Figure 3**, **Table 3**). Set A and Set B are independent MCMC draws from the same fitted posterior, **not** external clinical validation.

### 2.4 Causal Particle-Filter Adaptive MPC & H4 IUT / Holm Testing (Phase 4B)
Virtual patients (`V_pilot = 300` discarded; confirmatory `V_site = 2,000–5,000`) received weekly noisy imaging observations `V_obs = V_true * exp(N(0, 0.12^2))` (including doomed cells `N_D`). A causal GPU particle filter (`N_particles = 256`, systematic resampling at `ESS_pf < 0.5 * N_particles`) selected discrete remaining-horizon dose multipliers `{0.75..1.15}` snapped to `0.25 Gy` in `[0.50, 8.00] Gy/fx` subject to population MLE + Level 2 safety quantile guards (`p_OAR_pred <= tau_O`, `p_serial_pred <= min(0.005, p_serial_std + 0.002)`, `p_comp_pred <= min(0.085, p_comp_std + 0.005)`). Primary H4 error control is `"Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4"`. Secondary `R = 50` outer Level 1 replicates (`SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`) cannot alter primary MLE verdicts (**Figure 4**, **Table 4**).

### 2.5 Phase 5 Global Sensitivity, LQL, `W_95/5`, and Geometry Audits
Saltelli-Jansen Sobol (`N_sobol = 512`) and Morris (`R_morris = 40`) indices quantified parameter drivers across `1A`, `2A`, `3`, and `4`. Two-level NTCP sweeps, Guerrero-Li LQL vs LQ high-dose OAR audits, `W_95/5` ratios, independent-per-organ Tier B (`V_geom = 2,000`), and OpenKBP `N = 167` 3-OAR sensitivity (`EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`) were computed programmatically (**Figure 5**, **Table 5**).

---

## 3. Results

### 3.1 Phase 3 Multi-Lens Optimization & Phase 4A Posterior Confirmation
Tier 2 NSGA-III converged or reached `400` generations across all six configurations (**Table 2**, **Figure 1**), with Lens 3 achieving dynamic iso-TCP total-dose reductions (`lambda* = 0.7204–0.8726`) and Lens 2 H2b spanning `[-197.97%, 114.10%]` (**Figure 2**).

In Phase 4A (**Table 3**, **Figure 3**), both Set A (`split_rhat_max = 1.003`, `ess_min = 1,825.2`) and Set B (`split_rhat_max = 1.0013`, `ess_min = 1,947.8`) passed convergence gates, with all Set B `MCSE <= 0.008765 <= 0.010`. H1a strict multi-objective dominance was confirmed on `1A_HNSCC_Pure` (`p_setB_h1a_union = 1.0`, `MCSE = 0.0`) and `1B_HNSCC_Hybrid` (`p_setB_h1a_union = 0.992`, `MCSE = 0.002817`), and not confirmed on `2A_NSCLC_Belderbos_RT` (`0.1385`), `2B_NSCLC_Huang_CRT` (`0.1525` High/Moderate, `0.016` Low), or `3_PROSTATE` (`0.639667`, `N = 3,000`). H1b single-champion strict non-worsening was `0.0` (`NOT_CONFIRMED`) because Set A `max E[P+_indep]` champions traded slightly higher OAR NTCP (`<= tau_O`) for higher `TCP_EoT` (`secondary_p_h1b_tau_only = 0.999` for `1A`, `0.987` for `1B`, `0.982333` for `3_PROSTATE`).

### 3.2 Phase 4B H4 Noisy Adaptive MPC
All four primary safety sites passed one-sided Holm (`alpha = 0.025`, **Table 4**, **Figure 4**): `2A_NSCLC_Belderbos_RT` (`V = 3,809`, `log10(p_IUT) = -10.6793`, `hat_p_comp_mpc = 0.071410` vs `0.158834`), `3_PROSTATE` (`V = 2,000`, `log10(p_IUT) = -9.4137`, `M_s` empty), `1A_HNSCC_Pure` (`V = 2,738`, `log10(p_IUT) = -7.1400`, `hat_p_comp_mpc = 0.067933` vs `0.145362`), and `4_GBM` (`V = 2,000`, `log10(p_IUT) = -5.4579`). Paired Wilcoxon efficacy (`alpha = 0.05` Holm) was confirmed on `3_PROSTATE` (`median ΔP+ = +0.098525`, `p = 0.0`) and `1A_HNSCC_Pure` (`median ΔP+ = +0.063455`, `p = 8.91e-49`), and not confirmed on `2A_NSCLC_Belderbos_RT` (`p = 0.229059`). Exploratory `1B_HNSCC_Hybrid` passed safety IUT (`log10(p_IUT) = -10.8922`), whereas `2B_NSCLC_Huang_CRT` triggered the `> 10%` composite veto (`hat_p_comp_mpc = 0.3870 > 0.10`, `I_veto = True`). Secondary `R = 50` outer sensitivity passed `39/50` (`0.78`) in `1A`, `34/50` (`0.68`) in `2A`, `47/50` (`0.94`) in `3_PROSTATE`, and `34/50` (`0.68`) in `4_GBM`.

### 3.3 Phase 5 Sensitivity Audits
Global Sobol sensitivity (**Table 5**, **Figure 5**) identified `alpha_s` as the dominant `ΔP+_indep` driver in `1A` (`S_Ti = 0.880`) and `2A` (`0.869`), `beta_s` in `3_PROSTATE` (`0.752`), and `rho_clon` in `4_GBM` (`0.882`). Level 1 `4K x 4K` copula correlation sweeps (evaluated on locked `best_h1a`, including all `78` OpenKBP cases for `1A`/`1B`) showed stable mean composite NTCP (`0.488–0.490` in `1A`, `0.021–0.028` in `3_PROSTATE`). Guerrero-Li LQL vs LQ OAR divergence reached `max |ΔNTCP| = 0.117318` in `3_PROSTATE` (`10.25 Gy/fx` exploratory) with zero feasibility flips across all 6 configs. `W_95/5` was resolved in `1A` (`0.64865`), `1B` (`0.622775`), `2A` (`0.632645`), `3_PROSTATE` (`0.897338`), and `4_GBM` (`0.93026`), and `UNATTAINABLE_BASELINE_GT_5PCT` (`16.38% > 5%`) on `2B_NSCLC_Huang_CRT`. Independent-per-organ Tier B (`V_geom = 2,000`) and OpenKBP `N = 167` 3-OAR sensitivity (`132/167` feasible for `best_h1a` vs `128/167` for `S_std`) corroborated primary findings.

---

## 4. Discussion & Limitations

Non-uniform fractionation and causal adaptive MPC demonstrate consistent *in silico* safety and efficacy gains in HNSCC and prostate configurations, whereas high baseline oesophageal toxicity in `2B_NSCLC_Huang_CRT` limits feasibility. Key limitations include reliance on *in vitro* survival fits (`Set A`/`Set B` internal posterior draws rather than prospective clinical trials), provisional Level 2 heterogeneity parameters, cross-cohort extrapolation in `2A_NSCLC_Belderbos_RT`, and `G_eff` approximations in non-LQ kernels.

---

## 5. Data & Code Availability

All MIT-licensed source code, preregistered manifests (`https://osf.io/b7nwa/`), auto-generated tables (`manuscript/tables/`), and 300-dpi PNG/SVG figures (`results/phase5/figures/`) are archived in this repository with SHA-256 verification (`scripts/verify_release_reproducibility.py`, `scripts/verify_manuscript_numbers.py`).

---

## References

1. Emami B, et al. Tolerance of normal tissue to therapeutic irradiation. *Int J Radiat Oncol Biol Phys*. 1991; doi: `10.1016/0360-3016(91)90172-Z`.
2. Belderbos J, et al. Acute esophageal toxicity in non-small cell lung cancer patients after high dose conformal radiotherapy. *Radiother Oncol*. 2005; doi: `10.1016/j.radonc.2005.03.021`.
3. Christianen ME, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation. *Radiother Oncol*. 2012; doi: `10.1016/j.radonc.2011.08.009`.
4. Huang EX, et al. Modeling the risk of radiation-induced acute esophagitis for combined Washington University and RTOG trial 93-11 lung cancer patients. *Int J Radiat Oncol Biol Phys*. 2012; doi: `10.1016/j.ijrobp.2011.02.052`.
5. Dijkema T, et al. Parotid gland function after radiotherapy: the combined Michigan and Utrecht experience. *Int J Radiat Oncol Biol Phys*. 2010; doi: `10.1016/j.ijrobp.2009.07.1708`.
6. Rancati T, et al. Fitting late rectal bleeding data using different NTCP models. *Int J Radiat Oncol Biol Phys*. 2009; doi: `10.1016/j.ijrobp.2009.03.078`.
7. Babier A, et al. OpenKBP: The open-access knowledge-based planning grand challenge. *Med Phys*. 2021; `https://github.com/ababier/open-kbp`.
