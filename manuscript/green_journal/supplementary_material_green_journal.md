# Supplementary Material

**Exploring Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Preregistered Multi-Site In Silico Study**

*(Blinded Technical Appendix — Sections S1–S7, Supplementary Tables S1–S6, Supplementary Figures S1–S4)*

---

## S1. Protocol Preregistration, Deviations, and Data Licensing

This study was preregistered prior to data access and simulation execution under RFIE Protocol v3.4.9a (anonymized protocol package provided in the blinded supplementary archive; full public registration link provided on the Title Page for editorial verification). Two timestamped post-registration addenda govern the Head and Neck (OpenKBP) cohort:
1. **`OSF_Deviation_001` (OpenKBP Complete-Contour Cohort):** Pre-registered Gate 10 required $N_{\min} = 100$ complete-contour plans out of 200 synthetic OpenKBP planning cases (`train-pats`, `pt_1..pt_200`; Babier et al., *Med Phys* 2021). Inspection revealed only 78/200 complete-contour plans (`Larynx.csv` present in 100/200; 22 lacking $\ge 1$ other OAR). Zero imputation was performed; primary `1A_HNSCC_Pure` used $N = 78$ complete-contour plans, while the remaining $N = 167$ 3-OAR plans were isolated strictly for Phase 5 contour-availability sensitivity (`EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`).
2. **`OSF_Deviation_002` (Matched `N = 31` Cohort Feasibility):** Only 31/78 complete-contour plans were simultaneously feasible under `S_std` (70 Gy/35 fx) across all 4 LKB OARs. Primary `H1a`/`H1b` and Phase 4B sampling were restricted to the matched $N = 31$ `S_std`-feasible subset; the $N = 47$ `S_std`-infeasible subset was archived separately.

**OpenKBP / TCIA Licensing Separation:** Synthetic IMRT dose distributions from OpenKBP are distinct from underlying TCIA-sourced CT/contour collections, whose licensing and limited-access conditions are collection-specific under TCIA policy. No raw TCIA CT images or raw OpenKBP files are redistributed; only code and derived aggregate summaries/metrics are archived. Core simulation modules are MIT-licensed; external GPL-3.0 reference verification (`anqif/opt_frac@2798c60`, Gate 9) executed strictly out-of-tree via JSON-over-stdout subprocess (`0.0%` relative discrepancy).

---

## S2. Six Non-Pooled Configurations and Registry-Verified Caps

All six configurations (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`, `3_PROSTATE`, `4_GBM`) were evaluated strictly without pooling against all 16 rows of `clinical_ntcp_registry.csv`:
- **HNSCC (`1A`, `1B`):** Spinal cord (`1%`), brainstem (`1%`), contralateral parotid (`25%`), larynx (`25%`), plus exploratory SPCM/SGL dysphagia (`35%`, logistic).
- **NSCLC (`2A`, `2B`):** Normal lungs (`20%`), spinal cord (`1%`), pericardium (`5%`), plus Belderbos non-concurrent LKB oesophagus (`30%`, `2A`) or Huang physical mean-dose logistic oesophagus (`55%`, `2B`; analyst-selected computational cap calibrated to synthetic DVH baselines, not a clinical tolerance).
- **Prostate (`3`):** Rectum (`15%`), urinary bladder (`15%`), worst femoral head (`5%`).
- **GBM (`4`):** Brainstem (`1%`), optic pathway (`1%`), normal brain (`5%`).
- **Two-Level NTCP Framing:** Level 1 outer copula scenarios (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16` rows) are tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`; Level 2 inner patient heterogeneity ($\sigma_{\mathrm{pat}} = 0.08$, $\sigma_{\mathrm{logit}} = 0.40$, $\rho_{\mathrm{pat}} = 0.25$) is tagged `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`.
- **Cross-Cohort Extrapolation (`2A_NSCLC_Belderbos_RT`, `model_conditional_cross_cohort_extrapolation`):** Pairs KROG 09-03 concurrent-CRT tumour kinetics with Belderbos et al. (2005) non-concurrent LKB oesophagus ($n = 119$: 74 RT-alone + 45 sequential CRT).
- **Baseline Unattainability (`2B_NSCLC_Huang_CRT`, `UNATTAINABLE_BASELINE_GT_5PCT`):** Zero-dose oesophageal NTCP (`16.38%`) exceeds `5%`, rendering `W_95/5` unattainable.

---

## S3. Exact Mathematical Formulations

1. **Tumour 4-State Hybrid Impulse–ODE:** Tracks $(N_s, N_h, N_r, N_d)$ with Markov repair ($T_{1/2}$), OER modulation, and post-lag exponential repopulation ($\lambda_{\mathrm{repop}}$ after $T_k$). $\mathrm{TCP}_{\mathrm{EoT}} = \exp(-N_{\mathrm{surv}})$, with $\log_{10}(N_{\mathrm{surv}})$ tie-breaking.
2. **OAR Markov Lea–Catcheside Kernel & Exact Per-Bin EQD2:**
   $$\mathrm{EQD2}_k = \frac{s_k D + s_k^2 Q_{\mathrm{eff}} / \rho_O}{1 + 2 / \rho_O}$$
   Volume-weighted mean over 20 DVH bins for parallel/mixed OARs and maximum over active bins for serial OARs. Physical-dose logistic OARs report mean physical dose (Gy) with `EQD2 = null`.
3. **Restricted Convex OAR-BED QP Benchmark:** Fixed-$n$, fixed-total-dose convex QP using exact DVH $E[s^2]$ with post-rounding primal, KKT, and OAR feasibility checks (`0.0` violation across all 6 configurations; equal-dose `S_std` sanity check, not a global optimum).

---

## S4. Phase 3 Tier 2 Search, Lens 2 (`H2b`), and Lens 3 Summary

**Table S1.** Tier 2 NSGA-III, Convex QP, and Lens 3 summary across all six configurations.

| Config | NSGA-III Gens | Pareto Elites | Champ `P+_indep` | Convex QP Min Eig | Lens 3 Min $\lambda^*$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1A_HNSCC_Pure` | 178 | 2,560 | 0.8279 | 8.03 | 0.6364 |
| `1B_HNSCC_Hybrid` | 119 | 2,559 | 0.4548 | 8.03 | 0.6486 |
| `2A_NSCLC_Belderbos_RT` | 172 | 2,560 | 0.4601 | 10.02 | 0.6035 |
| `2B_NSCLC_Huang_CRT` | 109 | 2,560 | 0.1656 | 9.95 | Unattainable (>5% baseline) |
| `3_PROSTATE` | 100 | 2,560 | 0.7136 | 2.92 | 0.9156 |
| `4_GBM` | 100 | 2,560 | 0.1322 | 25.43 | 0.9408 |

In Lens 3, $60/60$ scaled schedules were OAR-feasible (`oar_feasible = True`) and $52/60$ satisfied schedule bounds (`schedule_feasible = True`, 8 violated `<= 8.0 Gy/fx` or `OTT <= 56 d`).

---

## S5. Phase 4A Bayesian Calibration, Stacking, and Set B Diagnostics

- **Dataset & Cross-Validation:** `2,853` direct surviving-fraction records (`3,133` strict photon records overall; `16` unresolved excluded; `0` derived $\alpha/\beta$ points pooled). Protocol A chronological CV was skipped (`0` verified publication years). Protocol C fell back from tripartite graph grouping (`55.77%` largest component) to experiment+DOI grouping (`513` components, `9.99%` largest), complemented by **five-fold cell-line-grouped cross-validation across 341 cell-line groups**.
- **HMC Diagnostics:** $\hat{R}_{\max} = 1.0008$, bulk $\mathrm{ESS}_{\min} = 2{,}400.0$, tail $\mathrm{ESS}_{\min} = 1{,}618.8$, $0$ divergences, $\mathrm{E\text{-}BFMI}_{\min} = 1.496$.
- **Clustered Stacking Weights (95% Cluster-Bootstrap CI):** `USC` $0.7967$ ($[0.0000, 1.0000]$), `LQ` $0.2033$ ($[0.0000, 0.4387]$), `LQL` $0.0000$ ($[0.0000, 0.9148]$), `IndRep` $0.0000$ ($[0.0000, 0.3209]$).

---

## S6. Phase 4B Telemetry & Phase 5 Sensitivity Audits

- **Phase 4B Peak VRAM, Telemetry, & Error Control:** Chunked GPU evaluation ($\le 500$ VPs/chunk) capped peak VRAM at `0.6383 GB` (`< 4.5 GB` cap, zero OOM warnings). Across all six cohorts (`V = 2,619 / 3,095 / 2,000 / 2,000 / 5,000 [req. 5,357] / 3,571`), `residual_guard_breach_rate = 0.0%` and `no_sched_feas_halt_count = 0`; `no_safe_action_rate` was `9.99%` (`1A`), `33.25%` (`2A`), `0.00%` (`3`), `0.00%` (`4`), `24.57%` (`1B`), and `100.0%` (`2B`). Safety IUT uses MaxSafe Tango / unstratified Tango 1998 (C1/C3) and finite-sample Hoeffding bounds (C2/C4); efficacy uses tie-corrected asymptotic normal Wilcoxon approximation. Secondary $R = 50$ outer sensitivity (`SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`) cannot alter primary decisions.
- **Phase 5 Global Sensitivity (`n_boot = 2,000`), LQL Scope, & Contour Availability:** Four primary sites evaluated across 8 tumour + 2 shared OAR parameters (row-bootstrap $S_{Ti}$, `n_boot = 2,000`) and randomized-direction Morris (`pos_step_frac = 0.556`, design step-direction balance; Morris $\mu^*$ vs. Sobol $S_{Ti}$ Spearman $\rho = 0.9762$ [`1A`] and `1.0000` [`2A`, `3`, `4`]). LQL high-dose audit is tagged `LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL`, with global maxima in `3_PROSTATE` (`11.83%` primary, `12.64%` exploratory). OpenKBP $N = 167$ 3-OAR sensitivity includes the $N = 78$ pool and is not external validation.

---

## S7. Supplementary Figures

- **Supplementary Figure S1 (`supp_s1_pareto_frontiers.png`):** Multi-objective Pareto frontiers across Tier 1 and Tier 2 NSGA-III (`best_h1a` vs `h1b_champion`).
- **Supplementary Figure S2 (`supp_s2_lens2_lens3_mechanistic.png`):** Lens 2 `H2b` 3x3 crossover matrix and Lens 3 dynamic iso-TCP $\lambda^*$ profiles.
- **Supplementary Figure S3 (`supp_s3_phase4a_calibration_h1.png`):** Experiment-clustered ELPD comparison, Set B posterior predictive checks, and operating-point sensitivity.
- **Supplementary Figure S4 (`supp_s4_phase5_sensitivity_suite.png`):** Full 4-site Sobol $S_{Ti}$ (`n_boot = 2,000`), Morris $\mu^*$ vs $\mu$, LQL guardrail audit, and $N = 167$ 3-OAR contour sensitivity.
