# Supplementary Material

**Manuscript Title:** Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Multi-Site Radiobiological Modelling Study

*Double-blinded technical appendix. All author identities, ORCIDs, repository handles, and public registration links are omitted for peer review.*

---

## S1. Protocol Preregistration, Deviations, and Data Licensing

- **Preregistered Protocol:** Publicly preregistered computational protocol (v3.4.9a; URL omitted for blinding). Five of six active parameter manifests are byte-identical (canonical LF) to the locked preregistration snapshot.
- **OSF_Deviation_001 (OpenKBP Minimum Complete-Contour Threshold):** Pre-registered `min_eligible_required = 100` vs observed `78 / 200` complete 4-OAR synthetic cases (`Larynx.csv` absent in 100/200 cases). Primary analyses use the complete-contour cohort without imputation.
- **OSF_Deviation_002 (HNSCC Matched N = 31 Cohort):** Isolates the `N = 31` `S_std`-feasible complete-contour primary cohort from the `N = 47` infeasible subset and from the overlapping `N = 167` 3-OAR sensitivity cohort (`EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`).
- **OSF_Deviation_003 (Exploratory Option B Extensions):** Post-preregistration exploratory additions expanding the schedule taxonomy to 221 schedules, adding a 3-tier G2/M checkpoint arrest sensitivity (`EXPLORATORY_OPTION_B_CELL_CYCLE_EXTENSION`), and adding an exploratory circulating blood-dose / EDIC index (`INTEGRAL_BODY_DOSE_PARAMETRIC_SENSITIVITY_NO_WHOLE_BODY_CT`). These extensions never alter locked v3.4.9a primary decisions.
- **OpenKBP / TCIA Licensing:** Synthetic OpenKBP IMRT planning cases are separate from underlying TCIA-sourced CT/contours whose licensing and limited-access conditions are collection-specific under TCIA policy. No raw TCIA CT images or raw OpenKBP files are redistributed.

---

## S2. Six Non-Pooled Configurations and Registry-Verified OAR Caps (Table S1)

All six configurations are analysed strictly without pooling: `1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`, `3_PROSTATE`, and `4_GBM`.

**Table S1.** Registry-verified organ-at-risk (OAR) NTCP model definitions, hard feasibility caps (τ_O), and outer uncertainty provenance (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16`, tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`).

| Site | Mode Scope | OAR | Model | τ_O | Outer Source | Source DOI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| HNSCC | Pure_OpenKBP_AND_Hybrid | spinal_cord | LKB | 1% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| HNSCC | Pure_OpenKBP_AND_Hybrid | brainstem | LKB | 1% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| HNSCC | Pure_OpenKBP_AND_Hybrid | parotid_contralateral | LKB | 25% | PUBLISHED_95CI | 10.1016/j.ijrobp.2009.07.1708 |
| HNSCC | Pure_OpenKBP_AND_Hybrid | larynx | LKB | 25% | PUBLISHED_SD_1D_68PCT_INTERVAL | 10.1016/j.ijrobp.2009.03.079 |
| HNSCC | Hybrid_Dysphagia_Mode_ONLY | swallowing_spcm_sgl | Logistic_Regression | 35% | PUBLISHED_95CI | 10.1016/j.radonc.2011.08.009 |
| NSCLC | Primary | normal_lungs | LKB | 20% | PUBLISHED_95CI | 10.1016/S0360-3016(02)03986-X |
| NSCLC | Branch_2A_Belderbos_RT_PrimaryH4_AND_CoPrimaryPareto | esophagus_acute_rt_alone_belderbos2005 | LKB | 30% | PUBLISHED_95CI | 10.1016/j.radonc.2005.03.021 |
| NSCLC | Branch_2B_Huang2012_CRT_CoPrimaryParallelPareto_AND_ExploratoryH4 | esophagus_acute_crt_huang2012 | Logistic_Regression | 55% | PUBLISHED_95CI | 10.1016/j.ijrobp.2011.02.052 |
| NSCLC | Primary | spinal_cord | LKB | 1% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| NSCLC | Primary | pericardium | LKB | 5% | PROVISIONAL_CV_ASSUMPTION | 10.1016/S0360-3016(97)00584-1 |
| PROSTATE | Primary | rectum | LKB | 15% | PUBLISHED_95CI | 10.1016/j.ijrobp.2009.03.078 |
| PROSTATE | Primary | urinary_bladder | LKB | 15% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| PROSTATE | Primary | femoral_head_worst | LKB | 5% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| GBM | Primary | brainstem | LKB | 1% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| GBM | Primary | optic_pathway | LKB | 1% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |
| GBM | Primary | normal_brain | LKB | 5% | PROVISIONAL_CV_ASSUMPTION | 10.1016/0360-3016(91)90172-Z |

---

## S3. Mathematical Formulations and Uncertainty Provenance

- **Tumour Dynamics (LQ / USC + Repopulation + Hypoxia):** Sublethal damage repair (`T_1/2,T = 1.0 h`), accelerated repopulation lag (`T_k = 28, 21, 42, 14 d` for HNSCC, NSCLC, prostate, GBM) and effective doubling time (`T_eff = 3, 4, 20, 5 d`), hypoxic fraction `f_H0 = 0.20`, `OER_α = 2.5`, `OER_β = 2.8`, clonogen density `ρ_clon = 1.0e6 cells/cm³`, initial tumour volumes `V_0 = 25, 45, 35, 30 cm³`, and tumour `α/β = 10.0, 10.0, 1.8, 8.0 Gy`.
- **OAR Models:** Exact per-bin DVH-averaged EQD2 with LKB probit models and published logistic models (Christianen swallowing SPCM/SGL; Huang concurrent-CRT esophagitis). High-dose LQL sensitivity applies strictly to LKB models (`LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL`).
- **Two-Level NTCP Sensitivity:** Outer copula scenarios are tagged `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`. Inner patient heterogeneity (`σ_pat = 0.08`, `σ_logit = 0.40`, `ρ_pat = 0.25`) is tagged `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`. `2B_NSCLC_Huang_CRT` carries `model_conditional_cross_cohort_extrapolation` and `UNATTAINABLE_BASELINE_GT_5PCT`.
- **Set A / Set B Posterior Evaluation:** Independent MCMC draws (`N = 2,400` each) from the same experiment-clustered *in vitro* posterior (`2,853` direct-SF records; `0` derived α/β pooled; Yao cluster stacking `USC 79.7% / LQ 20.3%`, `rank_split_rhat_max = 1.0008`, `bulk_ess_min = 2,400.0`, `0` divergences; 5-fold cell-line-grouped CV across 341 cell-line groups).
- **Adaptive Control & Error Control:** Asymptotic FWER ≤ 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4. Secondary `R = 50` outer sensitivity carries `SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`.

---

## S4. Complete 221-Schedule Clinical Taxonomy Catalogue (Table S2)

Code-name crosswalk for main-text clinician labels: `S_std` = Standard Uniform RT; `best_h1a` = OAR-Sparing candidate; `h1b_champion` = Max-Control candidate; `1A_HNSCC_Pure` = HNSCC (Std OARs); `1B_HNSCC_Hybrid` = HNSCC (+Dysphagia); `2A_NSCLC_Belderbos_RT` = NSCLC (Belderbos LKB); `2B_NSCLC_Huang_CRT` = NSCLC (Conc. CRT); `3_PROSTATE` = Localized Prostate; `4_GBM` = Glioblastoma.

**Table S2.** Complete catalogue of all 221 evaluated schedules across ten families and six non-pooled configurations.

| Config | Family | Schedule | n_fx | Total Gy | OTT (d) | TCP_EoT | Max OAR NTCP | Feasible | P+_indep | R_blood | EDIC (mid Gy) | Immunogenic Window |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1A_HNSCC_Pure | Family 1 - Standard | S_std | 35 | 70.00 | 46.0 | 0.4985 | 0.0769 | True | 0.4355 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 2 - Clinical Altered | RTOG9003_Hyperfx | 68 | 81.60 | 45.2 | 0.9284 | 0.0883 | False | 0.7773 | 1.335 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 2 - Clinical Altered | RTOG9003_ConcBoost | 42 | 72.00 | 39.2 | 0.8459 | 0.0781 | True | 0.7367 | 1.065 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 2 - Clinical Altered | DAHANCA_6fx_wk | 35 | 70.00 | 39.0 | 0.8124 | 0.0769 | True | 0.7097 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 3 - Front-Loaded | Front_42211_raw | 35 | 70.00 | 46.0 | 0.6796 | 0.1073 | False | 0.5526 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 3 - Front-Loaded | Front_42211_isoBED | 35 | 67.22 | 46.0 | 0.3955 | 0.0804 | False | 0.3385 | 0.960 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 3 - Front-Loaded | Front_32221_raw | 35 | 70.00 | 46.0 | 0.5624 | 0.0811 | False | 0.4813 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 3 - Front-Loaded | Front_32221_isoBED | 35 | 69.03 | 46.0 | 0.4609 | 0.0781 | True | 0.3999 | 0.986 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 3 - Front-Loaded | Front_52111_raw | 35 | 70.00 | 46.0 | 0.8100 | 0.1841 | False | 0.5936 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 3 - Front-Loaded | Front_52111_isoBED | 35 | 64.80 | 46.0 | 0.3107 | 0.0859 | False | 0.2605 | 0.926 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 4 - Back-Loaded | Back_11224_raw | 35 | 70.00 | 46.0 | 0.7055 | 0.1073 | False | 0.5737 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 4 - Back-Loaded | Back_11224_isoBED | 35 | 67.22 | 46.0 | 0.4300 | 0.0804 | False | 0.3680 | 0.960 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 4 - Back-Loaded | Back_12223_raw | 35 | 70.00 | 46.0 | 0.5782 | 0.0811 | False | 0.4949 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 4 - Back-Loaded | Back_12223_isoBED | 35 | 69.03 | 46.0 | 0.4781 | 0.0781 | True | 0.4148 | 0.986 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 4 - Back-Loaded | Back_11125_raw | 35 | 70.00 | 46.0 | 0.8350 | 0.1841 | False | 0.6119 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 4 - Back-Loaded | Back_11125_isoBED | 35 | 64.80 | 46.0 | 0.3595 | 0.0859 | False | 0.3013 | 0.926 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 5 - Alternating Hi-Lo | Alt_41410_raw | 28 | 70.00 | 45.0 | 0.8735 | 0.2146 | False | 0.6133 | 0.961 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 5 - Alternating Hi-Lo | Alt_31312_raw | 35 | 70.00 | 46.0 | 0.6331 | 0.0868 | False | 0.5291 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 5 - Alternating Hi-Lo | Alt_31310_raw | 28 | 56.00 | 45.0 | 0.0000 | 0.0558 | True | 0.0000 | 0.769 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 6 - Macro-Ramps | Weekly_Esc_1.5_to_2.5 | 35 | 70.00 | 46.0 | 0.5315 | 0.0781 | True | 0.4618 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 6 - Macro-Ramps | Weekly_Taper_2.5_to_1.5 | 35 | 70.00 | 46.0 | 0.5047 | 0.0781 | True | 0.4386 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 6 - Macro-Ramps | Late_Conc_Ramp_1.75_to_2.5 | 35 | 68.75 | 46.0 | 0.3927 | 0.0746 | True | 0.3463 | 0.982 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 6 - Macro-Ramps | SplitCourse_1wk_Break | 35 | 70.00 | 53.0 | 0.0963 | 0.0769 | True | 0.0841 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 7 - Spaced Hypo | MWF_40402 | 21 | 70.00 | 46.0 | 0.8814 | 0.2462 | False | 0.5911 | 0.917 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 7 - Spaced Hypo | QOD_10fx | 10 | 60.00 | 18.0 | 0.9849 | 0.3853 | False | 0.5314 | 0.710 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 1A_HNSCC_Pure | Family 7 - Spaced Hypo | BiWeekly_8fx | 8 | 52.00 | 24.5 | 0.8785 | 0.2462 | False | 0.5932 | 0.600 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 1A_HNSCC_Pure | Family 7 - Spaced Hypo | Weekly_6fx | 6 | 42.00 | 35.0 | 0.0001 | 0.0789 | False | 0.0001 | 0.471 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap4h | 30 | 70.00 | 18.2 | 0.9825 | 0.1765 | False | 0.7275 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap6h | 30 | 70.00 | 18.2 | 0.9809 | 0.1421 | False | 0.7612 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap8h | 30 | 70.00 | 18.3 | 0.9806 | 0.1267 | False | 0.7770 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap10h | 30 | 70.00 | 18.4 | 0.9807 | 0.1199 | False | 0.7842 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap12h | 30 | 70.00 | 18.5 | 0.9808 | 0.1177 | False | 0.7866 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap16h | 30 | 70.00 | 18.7 | 0.9812 | 0.1241 | False | 0.7802 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 8 - Priming+Boost G2M | PrimeBoost_gap24h | 30 | 70.00 | 19.7 | 0.9843 | 0.1619 | False | 0.7436 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 9 - Locked Tier 2 | h1b_champion | 45 | 71.25 | 32.0 | 0.9501 | 0.0778 | True | 0.8279 | 1.068 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 9 - Locked Tier 2 | best_h1a | 38 | 66.75 | 29.4 | 0.9073 | 0.0696 | True | 0.8149 | 0.968 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 1 - Standard | S_std | 35 | 70.00 | 46.0 | 0.4985 | 0.1008 | True | 0.3916 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 2 - Clinical Altered | RTOG9003_Hyperfx | 68 | 81.60 | 45.2 | 0.9284 | 0.1764 | False | 0.6402 | 1.335 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 2 - Clinical Altered | RTOG9003_ConcBoost | 42 | 72.00 | 39.2 | 0.8459 | 0.1114 | True | 0.6546 | 1.065 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 2 - Clinical Altered | DAHANCA_6fx_wk | 35 | 70.00 | 39.0 | 0.8124 | 0.1008 | True | 0.6381 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 3 - Front-Loaded | Front_42211_raw | 35 | 70.00 | 46.0 | 0.6796 | 0.1073 | False | 0.4969 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 3 - Front-Loaded | Front_42211_isoBED | 35 | 67.22 | 46.0 | 0.3955 | 0.0876 | False | 0.3088 | 0.960 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 3 - Front-Loaded | Front_32221_raw | 35 | 70.00 | 46.0 | 0.5624 | 0.1008 | False | 0.4328 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 3 - Front-Loaded | Front_32221_isoBED | 35 | 69.03 | 46.0 | 0.4609 | 0.0960 | True | 0.3615 | 0.986 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 3 - Front-Loaded | Front_52111_raw | 35 | 70.00 | 46.0 | 0.8100 | 0.1841 | False | 0.5338 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 3 - Front-Loaded | Front_52111_isoBED | 35 | 64.80 | 46.0 | 0.3107 | 0.0859 | False | 0.2403 | 0.926 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 4 - Back-Loaded | Back_11224_raw | 35 | 70.00 | 46.0 | 0.7055 | 0.1073 | False | 0.5159 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 4 - Back-Loaded | Back_11224_isoBED | 35 | 67.22 | 46.0 | 0.4300 | 0.0876 | False | 0.3357 | 0.960 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 4 - Back-Loaded | Back_12223_raw | 35 | 70.00 | 46.0 | 0.5782 | 0.1008 | False | 0.4450 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 4 - Back-Loaded | Back_12223_isoBED | 35 | 69.03 | 46.0 | 0.4781 | 0.0960 | True | 0.3750 | 0.986 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 4 - Back-Loaded | Back_11125_raw | 35 | 70.00 | 46.0 | 0.8350 | 0.1841 | False | 0.5502 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 4 - Back-Loaded | Back_11125_isoBED | 35 | 64.80 | 46.0 | 0.3595 | 0.0859 | False | 0.2780 | 0.926 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 5 - Alternating Hi-Lo | Alt_41410_raw | 28 | 70.00 | 45.0 | 0.8735 | 0.2146 | False | 0.5514 | 0.961 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 5 - Alternating Hi-Lo | Alt_31312_raw | 35 | 70.00 | 46.0 | 0.6331 | 0.1008 | False | 0.4757 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 5 - Alternating Hi-Lo | Alt_31310_raw | 28 | 56.00 | 45.0 | 0.0000 | 0.0558 | True | 0.0000 | 0.769 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 6 - Macro-Ramps | Weekly_Esc_1.5_to_2.5 | 35 | 70.00 | 46.0 | 0.5315 | 0.1008 | True | 0.4153 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 6 - Macro-Ramps | Weekly_Taper_2.5_to_1.5 | 35 | 70.00 | 46.0 | 0.5047 | 0.1008 | True | 0.3943 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 6 - Macro-Ramps | Late_Conc_Ramp_1.75_to_2.5 | 35 | 68.75 | 46.0 | 0.3927 | 0.0947 | True | 0.3135 | 0.982 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 6 - Macro-Ramps | SplitCourse_1wk_Break | 35 | 70.00 | 53.0 | 0.0963 | 0.1008 | True | 0.0756 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 7 - Spaced Hypo | MWF_40402 | 21 | 70.00 | 46.0 | 0.8814 | 0.2462 | False | 0.5315 | 0.917 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 7 - Spaced Hypo | QOD_10fx | 10 | 60.00 | 18.0 | 0.9849 | 0.3853 | False | 0.4994 | 0.710 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 1B_HNSCC_Hybrid | Family 7 - Spaced Hypo | BiWeekly_8fx | 8 | 52.00 | 24.5 | 0.8785 | 0.2462 | False | 0.5697 | 0.600 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 1B_HNSCC_Hybrid | Family 7 - Spaced Hypo | Weekly_6fx | 6 | 42.00 | 35.0 | 0.0001 | 0.0789 | False | 0.0001 | 0.471 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap4h | 30 | 70.00 | 18.2 | 0.9825 | 0.1765 | False | 0.6542 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap6h | 30 | 70.00 | 18.2 | 0.9809 | 0.1421 | False | 0.6845 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap8h | 30 | 70.00 | 18.3 | 0.9806 | 0.1267 | False | 0.6987 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap10h | 30 | 70.00 | 18.4 | 0.9807 | 0.1199 | False | 0.7051 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap12h | 30 | 70.00 | 18.5 | 0.9808 | 0.1177 | False | 0.7073 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap16h | 30 | 70.00 | 18.7 | 0.9812 | 0.1241 | False | 0.7015 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 8 - Priming+Boost G2M | PrimeBoost_gap24h | 30 | 70.00 | 19.7 | 0.9843 | 0.1619 | False | 0.6686 | 0.973 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 9 - Locked Tier 2 | h1b_champion | 20 | 60.00 | 25.0 | 0.8498 | 0.0744 | True | 0.6978 | 0.780 | — | SUB_THRESHOLD_LT_6GY |
| 1B_HNSCC_Hybrid | Family 9 - Locked Tier 2 | best_h1a | 25 | 62.50 | 32.0 | 0.7848 | 0.0723 | True | 0.6467 | 0.842 | — | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 1 - Standard | S_std | 30 | 60.00 | 39.0 | 0.0000 | 0.0817 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 2 - Clinical Altered | CHART_54Gy_36fx | 36 | 54.00 | 11.5 | 0.0000 | 0.0600 | True | 0.0000 | 0.930 | 5.60 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 2 - Clinical Altered | RTOG0617_74Gy_37fx | 37 | 74.00 | 50.0 | 0.0000 | 0.1421 | True | 0.0000 | 1.281 | 7.69 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 2 - Clinical Altered | ModHypo_60Gy_20fx | 20 | 60.00 | 25.0 | 0.0013 | 0.0922 | True | 0.0011 | 0.936 | 5.95 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 3 - Front-Loaded | Front_42211_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0878 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 3 - Front-Loaded | Front_42211_isoBED | 30 | 57.62 | 39.0 | 0.0000 | 0.0782 | True | 0.0000 | 0.960 | 5.88 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 3 - Front-Loaded | Front_32221_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0837 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 3 - Front-Loaded | Front_32221_isoBED | 30 | 59.16 | 39.0 | 0.0000 | 0.0804 | True | 0.0000 | 0.986 | 6.04 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 3 - Front-Loaded | Front_52111_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0943 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 3 - Front-Loaded | Front_52111_isoBED | 30 | 55.55 | 39.0 | 0.0000 | 0.0752 | True | 0.0000 | 0.926 | 5.67 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 4 - Back-Loaded | Back_11224_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0878 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 4 - Back-Loaded | Back_11224_isoBED | 30 | 57.62 | 39.0 | 0.0000 | 0.0782 | True | 0.0000 | 0.960 | 5.88 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 4 - Back-Loaded | Back_12223_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0837 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 4 - Back-Loaded | Back_12223_isoBED | 30 | 59.16 | 39.0 | 0.0000 | 0.0804 | True | 0.0000 | 0.986 | 6.04 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 4 - Back-Loaded | Back_11125_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0943 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 4 - Back-Loaded | Back_11125_isoBED | 30 | 55.55 | 39.0 | 0.0000 | 0.0752 | True | 0.0000 | 0.926 | 5.67 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 5 - Alternating Hi-Lo | Alt_41410_raw | 24 | 60.00 | 38.0 | 0.0000 | 0.0966 | True | 0.0000 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 5 - Alternating Hi-Lo | Alt_31312_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0857 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 5 - Alternating Hi-Lo | Alt_31310_raw | 24 | 48.00 | 38.0 | 0.0000 | 0.0501 | True | 0.0000 | 0.770 | 4.82 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 6 - Macro-Ramps | Weekly_Esc_1.5_to_2.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.0823 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 6 - Macro-Ramps | Weekly_Taper_2.5_to_1.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.0823 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 6 - Macro-Ramps | Late_Conc_Ramp_1.75_to_2.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.0823 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 6 - Macro-Ramps | SplitCourse_1wk_Break | 30 | 60.00 | 46.0 | 0.0000 | 0.0817 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 7 - Spaced Hypo | MWF_40402 | 18 | 60.00 | 39.0 | 0.0000 | 0.0989 | True | 0.0000 | 0.921 | 5.91 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 7 - Spaced Hypo | QOD_10fx | 10 | 60.00 | 18.0 | 0.6554 | 0.1308 | False | 0.4329 | 0.852 | 5.71 | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 2A_NSCLC_Belderbos_RT | Family 7 - Spaced Hypo | BiWeekly_8fx | 8 | 52.00 | 24.5 | 0.0137 | 0.0997 | False | 0.0105 | 0.720 | 4.90 | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 2A_NSCLC_Belderbos_RT | Family 7 - Spaced Hypo | Weekly_6fx | 6 | 42.00 | 35.0 | 0.0000 | 0.0647 | False | 0.0000 | 0.564 | 3.91 | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap4h | 24 | 60.00 | 15.2 | 0.0094 | 0.0947 | False | 0.0077 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap6h | 24 | 60.00 | 15.2 | 0.0069 | 0.0925 | True | 0.0057 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap8h | 24 | 60.00 | 15.3 | 0.0066 | 0.0916 | True | 0.0055 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap10h | 24 | 60.00 | 15.4 | 0.0067 | 0.0913 | True | 0.0056 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap12h | 24 | 60.00 | 15.5 | 0.0070 | 0.0912 | True | 0.0058 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap16h | 24 | 60.00 | 15.7 | 0.0077 | 0.0915 | True | 0.0064 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 8 - Priming+Boost G2M | PrimeBoost_gap24h | 24 | 60.00 | 16.2 | 0.0146 | 0.0938 | True | 0.0121 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 9 - Locked Tier 2 | h1b_champion | 45 | 75.50 | 25.4 | 0.6177 | 0.1485 | True | 0.4706 | 1.357 | 7.98 | SUB_THRESHOLD_LT_6GY |
| 2A_NSCLC_Belderbos_RT | Family 9 - Locked Tier 2 | best_h1a | 42 | 58.00 | 24.9 | 0.0000 | 0.0727 | True | 0.0000 | 1.029 | 6.09 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 1 - Standard | S_std | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 2 - Clinical Altered | CHART_54Gy_36fx | 36 | 54.00 | 11.5 | 0.0000 | 0.4638 | True | 0.0000 | 0.930 | 5.60 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 2 - Clinical Altered | RTOG0617_74Gy_37fx | 37 | 74.00 | 50.0 | 0.0000 | 0.5999 | False | 0.0000 | 1.281 | 7.69 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 2 - Clinical Altered | ModHypo_60Gy_20fx | 20 | 60.00 | 25.0 | 0.0013 | 0.5050 | True | 0.0006 | 0.936 | 5.95 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 3 - Front-Loaded | Front_42211_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 3 - Front-Loaded | Front_42211_isoBED | 30 | 57.62 | 39.0 | 0.0000 | 0.4886 | True | 0.0000 | 0.960 | 5.88 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 3 - Front-Loaded | Front_32221_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 3 - Front-Loaded | Front_32221_isoBED | 30 | 59.16 | 39.0 | 0.0000 | 0.4993 | True | 0.0000 | 0.986 | 6.04 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 3 - Front-Loaded | Front_52111_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 3 - Front-Loaded | Front_52111_isoBED | 30 | 55.55 | 39.0 | 0.0000 | 0.4744 | True | 0.0000 | 0.926 | 5.67 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 4 - Back-Loaded | Back_11224_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 4 - Back-Loaded | Back_11224_isoBED | 30 | 57.62 | 39.0 | 0.0000 | 0.4886 | True | 0.0000 | 0.960 | 5.88 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 4 - Back-Loaded | Back_12223_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 4 - Back-Loaded | Back_12223_isoBED | 30 | 59.16 | 39.0 | 0.0000 | 0.4993 | True | 0.0000 | 0.986 | 6.04 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 4 - Back-Loaded | Back_11125_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 4 - Back-Loaded | Back_11125_isoBED | 30 | 55.55 | 39.0 | 0.0000 | 0.4744 | True | 0.0000 | 0.926 | 5.67 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 5 - Alternating Hi-Lo | Alt_41410_raw | 24 | 60.00 | 38.0 | 0.0000 | 0.5050 | True | 0.0000 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 5 - Alternating Hi-Lo | Alt_31312_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 5 - Alternating Hi-Lo | Alt_31310_raw | 24 | 48.00 | 38.0 | 0.0000 | 0.4231 | True | 0.0000 | 0.770 | 4.82 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 6 - Macro-Ramps | Weekly_Esc_1.5_to_2.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 6 - Macro-Ramps | Weekly_Taper_2.5_to_1.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 6 - Macro-Ramps | Late_Conc_Ramp_1.75_to_2.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 6 - Macro-Ramps | SplitCourse_1wk_Break | 30 | 60.00 | 46.0 | 0.0000 | 0.5050 | True | 0.0000 | 1.000 | 6.12 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 7 - Spaced Hypo | MWF_40402 | 18 | 60.00 | 39.0 | 0.0000 | 0.5050 | True | 0.0000 | 0.921 | 5.91 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 7 - Spaced Hypo | QOD_10fx | 10 | 60.00 | 18.0 | 0.6554 | 0.5050 | False | 0.2461 | 0.852 | 5.71 | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 2B_NSCLC_Huang_CRT | Family 7 - Spaced Hypo | BiWeekly_8fx | 8 | 52.00 | 24.5 | 0.0137 | 0.4502 | False | 0.0063 | 0.720 | 4.90 | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 2B_NSCLC_Huang_CRT | Family 7 - Spaced Hypo | Weekly_6fx | 6 | 42.00 | 35.0 | 0.0000 | 0.3835 | False | 0.0000 | 0.564 | 3.91 | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap4h | 24 | 60.00 | 15.2 | 0.0094 | 0.5050 | False | 0.0042 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap6h | 24 | 60.00 | 15.2 | 0.0069 | 0.5050 | True | 0.0031 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap8h | 24 | 60.00 | 15.3 | 0.0066 | 0.5050 | True | 0.0030 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap10h | 24 | 60.00 | 15.4 | 0.0067 | 0.5050 | True | 0.0031 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap12h | 24 | 60.00 | 15.5 | 0.0070 | 0.5050 | True | 0.0032 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap16h | 24 | 60.00 | 15.7 | 0.0077 | 0.5050 | True | 0.0035 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 8 - Priming+Boost G2M | PrimeBoost_gap24h | 24 | 60.00 | 16.2 | 0.0146 | 0.5050 | True | 0.0066 | 0.963 | 6.02 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 9 - Locked Tier 2 | h1b_champion | 24 | 66.00 | 21.9 | 0.3414 | 0.5462 | True | 0.1399 | 1.059 | 6.62 | SUB_THRESHOLD_LT_6GY |
| 2B_NSCLC_Huang_CRT | Family 9 - Locked Tier 2 | best_h1a | 25 | 52.75 | 13.5 | 0.0000 | 0.4553 | True | 0.0000 | 0.852 | 5.31 | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 1 - Standard | S_std | 39 | 78.00 | 52.0 | 0.0003 | 0.0161 | True | 0.0003 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 2 - Clinical Altered | CHHiP_60Gy_20fx | 20 | 60.00 | 25.0 | 0.0000 | 0.0045 | True | 0.0000 | 0.686 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 2 - Clinical Altered | HYPO_RT_PC_42.7Gy_7fx | 7 | 42.70 | 14.0 | 0.0001 | 0.0104 | True | 0.0001 | 0.427 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 3_PROSTATE | Family 2 - Clinical Altered | PACE_B_36.25Gy_5fx | 5 | 36.25 | 8.0 | 0.0000 | 0.0051 | True | 0.0000 | 0.351 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 3_PROSTATE | Family 3 - Front-Loaded | Front_42211_raw | 39 | 79.00 | 52.0 | 0.3104 | 0.0787 | True | 0.2860 | 1.013 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 3 - Front-Loaded | Front_42211_isoBED | 39 | 71.22 | 52.0 | 0.0000 | 0.0113 | True | 0.0000 | 0.913 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 3 - Front-Loaded | Front_32221_raw | 39 | 79.00 | 52.0 | 0.0256 | 0.0327 | True | 0.0248 | 1.013 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 3 - Front-Loaded | Front_32221_isoBED | 39 | 75.61 | 52.0 | 0.0001 | 0.0143 | True | 0.0001 | 0.969 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 3 - Front-Loaded | Front_52111_raw | 39 | 79.00 | 52.0 | 0.8085 | 0.2197 | False | 0.6309 | 1.013 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 3 - Front-Loaded | Front_52111_isoBED | 39 | 65.95 | 52.0 | 0.0000 | 0.0085 | True | 0.0000 | 0.845 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 4 - Back-Loaded | Back_11224_raw | 39 | 76.00 | 52.0 | 0.0812 | 0.0402 | True | 0.0780 | 0.974 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 4 - Back-Loaded | Back_11224_isoBED | 39 | 71.16 | 52.0 | 0.0000 | 0.0113 | True | 0.0000 | 0.912 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 4 - Back-Loaded | Back_12223_raw | 39 | 77.00 | 52.0 | 0.0030 | 0.0208 | True | 0.0030 | 0.987 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 4 - Back-Loaded | Back_12223_isoBED | 39 | 75.49 | 52.0 | 0.0002 | 0.0142 | True | 0.0002 | 0.968 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 4 - Back-Loaded | Back_11125_raw | 39 | 75.00 | 52.0 | 0.5187 | 0.1016 | True | 0.4660 | 0.962 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 4 - Back-Loaded | Back_11125_isoBED | 39 | 65.82 | 52.0 | 0.0000 | 0.0084 | True | 0.0000 | 0.844 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 5 - Alternating Hi-Lo | Alt_41410_raw | 32 | 80.00 | 52.0 | 0.9110 | 0.3096 | False | 0.6290 | 0.989 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 5 - Alternating Hi-Lo | Alt_31312_raw | 39 | 78.00 | 52.0 | 0.0838 | 0.0434 | True | 0.0801 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 5 - Alternating Hi-Lo | Alt_31310_raw | 32 | 64.00 | 52.0 | 0.0000 | 0.0034 | True | 0.0000 | 0.791 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 6 - Macro-Ramps | Weekly_Esc_1.5_to_2.5 | 39 | 77.50 | 52.0 | 0.0005 | 0.0163 | True | 0.0005 | 0.994 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 6 - Macro-Ramps | Weekly_Taper_2.5_to_1.5 | 39 | 78.50 | 52.0 | 0.0017 | 0.0207 | True | 0.0017 | 1.006 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 6 - Macro-Ramps | Late_Conc_Ramp_1.75_to_2.5 | 39 | 75.00 | 52.0 | 0.0000 | 0.0086 | True | 0.0000 | 0.962 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 6 - Macro-Ramps | SplitCourse_1wk_Break | 39 | 78.00 | 59.0 | 0.0001 | 0.0161 | True | 0.0001 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 7 - Spaced Hypo | MWF_40402 | 24 | 80.00 | 53.0 | 0.9498 | 0.3892 | False | 0.5802 | 0.941 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 7 - Spaced Hypo | QOD_10fx | 10 | 60.00 | 18.0 | 0.9616 | 0.4164 | False | 0.5611 | 0.625 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 3_PROSTATE | Family 7 - Spaced Hypo | BiWeekly_8fx | 8 | 52.00 | 24.5 | 0.8517 | 0.1940 | False | 0.6865 | 0.528 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 3_PROSTATE | Family 7 - Spaced Hypo | Weekly_6fx | 6 | 42.00 | 35.0 | 0.0923 | 0.0288 | True | 0.0897 | 0.414 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap4h | 24 | 78.00 | 15.2 | 0.9681 | 0.7742 | False | 0.2186 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap6h | 24 | 78.00 | 15.2 | 0.9618 | 0.6752 | False | 0.3124 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap8h | 24 | 78.00 | 15.3 | 0.9608 | 0.6209 | False | 0.3642 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap10h | 24 | 78.00 | 15.4 | 0.9614 | 0.5949 | False | 0.3895 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap12h | 24 | 78.00 | 15.5 | 0.9624 | 0.5860 | False | 0.3984 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap16h | 24 | 78.00 | 15.7 | 0.9648 | 0.6090 | False | 0.3772 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 8 - Priming+Boost G2M | PrimeBoost_gap24h | 24 | 78.00 | 16.2 | 0.9786 | 0.7258 | False | 0.2683 | 0.918 | — | SUB_THRESHOLD_LT_6GY |
| 3_PROSTATE | Family 9 - Locked Tier 2 | h1b_champion | 7 | 47.25 | 31.8 | 0.8599 | 0.1411 | True | 0.7386 | 0.473 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 3_PROSTATE | Family 9 - Locked Tier 2 | best_h1a | 7 | 38.50 | 34.8 | 0.0821 | 0.0155 | True | 0.0809 | 0.385 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 4_GBM | Family 1 - Standard | S_std | 30 | 60.00 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 2 - Clinical Altered | ShortCourse_40Gy_15fx | 15 | 40.05 | 18.0 | 0.0000 | 0.0000 | True | 0.0000 | 0.599 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 2 - Clinical Altered | EscModHypo_60Gy_20fx | 20 | 60.00 | 25.0 | 0.0000 | 0.0002 | True | 0.0000 | 0.936 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 3 - Front-Loaded | Front_42211_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0001 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 3 - Front-Loaded | Front_42211_isoBED | 30 | 57.25 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 0.954 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 3 - Front-Loaded | Front_32221_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 3 - Front-Loaded | Front_32221_isoBED | 30 | 59.03 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 0.984 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 3 - Front-Loaded | Front_52111_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0004 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 3 - Front-Loaded | Front_52111_isoBED | 30 | 54.90 | 39.0 | 0.0000 | 0.0001 | True | 0.0000 | 0.915 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 4 - Back-Loaded | Back_11224_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0001 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 4 - Back-Loaded | Back_11224_isoBED | 30 | 57.25 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 0.954 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 4 - Back-Loaded | Back_12223_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 4 - Back-Loaded | Back_12223_isoBED | 30 | 59.03 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 0.984 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 4 - Back-Loaded | Back_11125_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0004 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 4 - Back-Loaded | Back_11125_isoBED | 30 | 54.90 | 39.0 | 0.0000 | 0.0001 | True | 0.0000 | 0.915 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 5 - Alternating Hi-Lo | Alt_41410_raw | 24 | 60.00 | 38.0 | 0.0000 | 0.0006 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 5 - Alternating Hi-Lo | Alt_31312_raw | 30 | 60.00 | 39.0 | 0.0000 | 0.0001 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 5 - Alternating Hi-Lo | Alt_31310_raw | 24 | 48.00 | 38.0 | 0.0000 | 0.0000 | True | 0.0000 | 0.770 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 6 - Macro-Ramps | Weekly_Esc_1.5_to_2.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 6 - Macro-Ramps | Weekly_Taper_2.5_to_1.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 6 - Macro-Ramps | Late_Conc_Ramp_1.75_to_2.5 | 30 | 60.00 | 39.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 6 - Macro-Ramps | SplitCourse_1wk_Break | 30 | 60.00 | 46.0 | 0.0000 | 0.0000 | True | 0.0000 | 1.000 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 7 - Spaced Hypo | MWF_40402 | 18 | 60.00 | 39.0 | 0.0000 | 0.0009 | True | 0.0000 | 0.921 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 7 - Spaced Hypo | QOD_10fx | 10 | 60.00 | 18.0 | 0.0775 | 0.0548 | False | 0.0724 | 0.852 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 4_GBM | Family 7 - Spaced Hypo | BiWeekly_8fx | 8 | 52.00 | 24.5 | 0.0000 | 0.0195 | False | 0.0000 | 0.720 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 4_GBM | Family 7 - Spaced Hypo | Weekly_6fx | 6 | 42.00 | 35.0 | 0.0000 | 0.0024 | True | 0.0000 | 0.564 | — | IMMUNOGENIC_PRIMING_WINDOW_6_10GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap4h | 24 | 60.00 | 15.2 | 0.0000 | 0.0017 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap6h | 24 | 60.00 | 15.2 | 0.0000 | 0.0009 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap8h | 24 | 60.00 | 15.3 | 0.0000 | 0.0006 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap10h | 24 | 60.00 | 15.4 | 0.0000 | 0.0005 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap12h | 24 | 60.00 | 15.5 | 0.0000 | 0.0004 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap16h | 24 | 60.00 | 15.7 | 0.0000 | 0.0005 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 8 - Priming+Boost G2M | PrimeBoost_gap24h | 24 | 60.00 | 16.2 | 0.0000 | 0.0010 | True | 0.0000 | 0.963 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 9 - Locked Tier 2 | h1b_champion | 34 | 72.00 | 25.3 | 0.0004 | 0.0011 | True | 0.0004 | 1.227 | — | SUB_THRESHOLD_LT_6GY |
| 4_GBM | Family 9 - Locked Tier 2 | best_h1a | 29 | 55.00 | 20.9 | 0.0000 | 0.0000 | True | 0.0000 | 0.911 | — | SUB_THRESHOLD_LT_6GY |
| 1A_HNSCC_Pure | Family 10 - Adaptive MPC (Phase 4B) | Weekly_Adaptive_MPC_4c796f3 | 35 | 70.00 | Var | N/A | 0.0725 | True | 0.7419 | 1.000 | — | ADAPTIVE_MIXED |
| 1B_HNSCC_Hybrid | Family 10 - Adaptive MPC (Phase 4B) | Weekly_Adaptive_MPC_4c796f3 | 35 | 70.00 | Var | N/A | 0.0790 | True | 0.0384 | 1.000 | — | ADAPTIVE_MIXED |
| 2A_NSCLC_Belderbos_RT | Family 10 - Adaptive MPC (Phase 4B) | Weekly_Adaptive_MPC_4c796f3 | 30 | 60.00 | Var | N/A | 0.0850 | True | 0.0000 | 1.000 | — | ADAPTIVE_MIXED |
| 2B_NSCLC_Huang_CRT | Family 10 - Adaptive MPC (Phase 4B) | Weekly_Adaptive_MPC_4c796f3 | 30 | 60.00 | Var | N/A | 0.4276 | False | 0.0000 | 1.000 | — | ADAPTIVE_MIXED |
| 3_PROSTATE | Family 10 - Adaptive MPC (Phase 4B) | Weekly_Adaptive_MPC_4c796f3 | 39 | 78.00 | Var | N/A | 0.0380 | True | 0.2031 | 1.000 | — | ADAPTIVE_MIXED |
| 4_GBM | Family 10 - Adaptive MPC (Phase 4B) | Weekly_Adaptive_MPC_4c796f3 | 30 | 60.00 | Var | N/A | 0.0005 | True | 0.0000 | 1.000 | — | ADAPTIVE_MIXED |

---

## S5. Three-Tier Exploratory G2/M Arrest-Amplitude Sensitivity (Table S3)

Tagged `EXPLORATORY_OPTION_B_CELL_CYCLE_EXTENSION`. Evaluated across inter-fraction priming-to-boost gaps `{4, 6, 8, 10, 12, 16, 24} h` for four primary sites using a gamma-2 transient checkpoint wave peaking at `t_peak = 12.0 h` under three arrest amplitudes (`a_max = 0.20, 0.40, 0.70`), alongside Brenner continuous redistribution.

**Table S3.** Three-tier G2/M checkpoint arrest sensitivity (28 rows).

| Config | Gap (h) | Baseline TCP | Brenner TCP | Cons. a=0.20 TCP (Δ) | Mod. a=0.40 TCP (Δ) | Ideal a=0.70 TCP (Δ) | Binding OAR NTCP | OAR Feasible |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1A_HNSCC_Pure | 4 | 0.9825 | 0.9016 | 1.0000 (+0.0175) | 1.0000 (+0.0175) | 1.0000 (+0.0175) | 0.1765 | False |
| 1A_HNSCC_Pure | 6 | 0.9809 | 0.8968 | 1.0000 (+0.0191) | 1.0000 (+0.0191) | 1.0000 (+0.0191) | 0.1421 | False |
| 1A_HNSCC_Pure | 8 | 0.9806 | 0.8982 | 1.0000 (+0.0194) | 1.0000 (+0.0194) | 1.0000 (+0.0194) | 0.1267 | False |
| 1A_HNSCC_Pure | 10 | 0.9807 | 0.9004 | 1.0000 (+0.0193) | 1.0000 (+0.0193) | 1.0000 (+0.0193) | 0.1199 | False |
| 1A_HNSCC_Pure | 12 | 0.9808 | 0.9023 | 1.0000 (+0.0192) | 1.0000 (+0.0192) | 1.0000 (+0.0192) | 0.1177 | False |
| 1A_HNSCC_Pure | 16 | 0.9812 | 0.9043 | 1.0000 (+0.0188) | 1.0000 (+0.0188) | 1.0000 (+0.0188) | 0.1241 | False |
| 1A_HNSCC_Pure | 24 | 0.9843 | 0.9270 | 1.0000 (+0.0157) | 1.0000 (+0.0157) | 1.0000 (+0.0157) | 0.1619 | False |
| 2A_NSCLC_Belderbos_RT | 4 | 0.0094 | 0.0000 | 0.9917 (+0.9824) | 0.9987 (+0.9893) | 0.9993 (+0.9899) | 0.0947 | False |
| 2A_NSCLC_Belderbos_RT | 6 | 0.0069 | 0.0000 | 0.9949 (+0.9880) | 0.9988 (+0.9920) | 0.9993 (+0.9924) | 0.0925 | True |
| 2A_NSCLC_Belderbos_RT | 8 | 0.0066 | 0.0000 | 0.9959 (+0.9894) | 0.9989 (+0.9923) | 0.9993 (+0.9927) | 0.0916 | True |
| 2A_NSCLC_Belderbos_RT | 10 | 0.0067 | 0.0000 | 0.9963 (+0.9896) | 0.9989 (+0.9922) | 0.9993 (+0.9926) | 0.0913 | True |
| 2A_NSCLC_Belderbos_RT | 12 | 0.0070 | 0.0000 | 0.9964 (+0.9894) | 0.9990 (+0.9920) | 0.9993 (+0.9923) | 0.0912 | True |
| 2A_NSCLC_Belderbos_RT | 16 | 0.0077 | 0.0000 | 0.9957 (+0.9880) | 0.9989 (+0.9912) | 0.9993 (+0.9916) | 0.0915 | True |
| 2A_NSCLC_Belderbos_RT | 24 | 0.0146 | 0.0000 | 0.9904 (+0.9759) | 0.9992 (+0.9846) | 0.9994 (+0.9848) | 0.0938 | True |
| 3_PROSTATE | 4 | 0.9681 | 0.9482 | 0.9998 (+0.0317) | 0.9999 (+0.0318) | 0.9999 (+0.0318) | 0.7742 | False |
| 3_PROSTATE | 6 | 0.9618 | 0.9386 | 0.9998 (+0.0380) | 0.9999 (+0.0381) | 0.9999 (+0.0381) | 0.6752 | False |
| 3_PROSTATE | 8 | 0.9608 | 0.9375 | 0.9998 (+0.0390) | 0.9999 (+0.0391) | 0.9999 (+0.0391) | 0.6209 | False |
| 3_PROSTATE | 10 | 0.9614 | 0.9387 | 0.9998 (+0.0384) | 0.9999 (+0.0385) | 0.9999 (+0.0385) | 0.5949 | False |
| 3_PROSTATE | 12 | 0.9624 | 0.9404 | 0.9998 (+0.0374) | 0.9999 (+0.0375) | 0.9999 (+0.0376) | 0.5860 | False |
| 3_PROSTATE | 16 | 0.9648 | 0.9442 | 0.9998 (+0.0350) | 0.9999 (+0.0351) | 0.9999 (+0.0352) | 0.6090 | False |
| 3_PROSTATE | 24 | 0.9786 | 0.9669 | 0.9999 (+0.0213) | 0.9999 (+0.0213) | 1.0000 (+0.0214) | 0.7258 | False |
| 4_GBM | 4 | 0.0000 | 0.0000 | 0.9229 (+0.9229) | 0.9812 (+0.9812) | 0.9887 (+0.9887) | 0.0017 | True |
| 4_GBM | 6 | 0.0000 | 0.0000 | 0.9435 (+0.9435) | 0.9821 (+0.9821) | 0.9881 (+0.9881) | 0.0009 | True |
| 4_GBM | 8 | 0.0000 | 0.0000 | 0.9512 (+0.9512) | 0.9828 (+0.9828) | 0.9879 (+0.9879) | 0.0006 | True |
| 4_GBM | 10 | 0.0000 | 0.0000 | 0.9545 (+0.9545) | 0.9831 (+0.9831) | 0.9877 (+0.9877) | 0.0005 | True |
| 4_GBM | 12 | 0.0000 | 0.0000 | 0.9548 (+0.9548) | 0.9830 (+0.9830) | 0.9875 (+0.9875) | 0.0004 | True |
| 4_GBM | 16 | 0.0000 | 0.0000 | 0.9466 (+0.9466) | 0.9821 (+0.9821) | 0.9870 (+0.9870) | 0.0005 | True |
| 4_GBM | 24 | 0.0000 | 0.0000 | 0.9113 (+0.9113) | 0.9846 (+0.9846) | 0.9876 (+0.9876) | 0.0010 | True |

---

## S6. Supplementary Figures

- **Supplementary Figure S1.** Multi-objective Pareto frontiers across six non-pooled configurations (`supp_s1_pareto_frontiers`).
- **Supplementary Figure S2.** Constant tumour-BED (`Lens 2`) and dynamic iso-effect (`Lens 3`) mechanistic analyses (`supp_s2_lens2_lens3_mechanistic`).
- **Supplementary Figure S3.** Bayesian survival calibration diagnostics and Set B open-loop posterior distributions (`supp_s3_phase4a_calibration_h1`).
- **Supplementary Figure S4.** Full global sensitivity, Morris-Sobol concordance, and contour-availability suite (`supp_s4_phase5_sensitivity_suite`).

---

## S7. Disclaimer

All schedules, toxicity probabilities, G2/M checkpoint sweeps, and immune/blood-dose indices reported here are strictly **hypothesis-generating** computational modelling outputs and must not be interpreted as clinical treatment recommendations.
