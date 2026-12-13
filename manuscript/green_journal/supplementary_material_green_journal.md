# Supplementary Material (Blinded Technical & Audit Appendix)

**Title:** Revisiting a Century of Uniform Daily Fractionation: Temporally Modulated and Biologically Adaptive Radiotherapy Schedules Across Four Solid Tumours

**Non-Clinical Research Disclaimer:** Hypothesis-generating computational modelling study only; not a medical device and not validated for clinical treatment planning or delivery.

---

## Section S1. Mechanistic 7-R Hybrid Impulse–ODE & OAR NTCP Equations

Tumour clonogen kinetics track four compartments—sensitive ($N_s$), resistant ($N_r$), hypoxic ($N_h$), and doomed ($N_d$)—with continuous sublethal damage repair ($T_{1/2,T} = 1.0$ h), oxygen enhancement ratio (OER), reoxygenation, and logistic accelerated repopulation initiating at $T_k$ (`672 h` HNSCC, `504 h` NSCLC, `1008 h` prostate, `336 h` GBM). At each fraction beam-off impulse, viable-to-doomed transfer conserves total cell number (`max_impulse_transfer_err <= 2.2e-16` in `float64`). Normal-tissue models use continuous-time Markov Lea–Catcheside repair ($G_{\text{eff}}$) mapped into EQD2 and Lyman–Kutcher–Burman (LKB) NTCP across 14 LKB endpoints, plus physical/raw-dose logistic models for swallowing dysfunction (`swallowing_spcm_sgl`) and concurrent-CRT acute esophagitis (`esophagus_acute_crt_huang2012`).

All 16 outer NTCP uncertainty specifications (`6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16`) carry explicit `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR` and `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION` classifications (**Supplementary Table S2**).

---

## Section S2. Experiment-Clustered Bayesian Calibration & Stacking (R2)

To avoid pseudo-replication and derived-parameter circularity, survival calibration used strictly `2,853` direct-SF *in vitro* records (`0` derived $\alpha/\beta$ records pooled; `280` derived records excluded) across `341` cell-line groups (`16` unresolved photon records excluded). A Sherman–Morrison experiment-clustered hierarchical likelihood was sampled via 4-chain dense-Laplace-preconditioned HMC with Vehtari (2021) rank-normalized diagnostics:
- **Set A (`N_A = 2,400` draws):** `rank_split_rhat_max = 1.0008`, `bulk_ess_min = 2400.0`, `tail_ess_min = 1618.8`, `n_divergences = 0`, `e_bfmi_min = 1.496`.
- **Set B (`N_B = 3,000` draws):** `rank_split_rhat_max = 1.0030`, `bulk_ess_min = 3000.0`, `tail_ess_min = 2053.5`, `n_divergences = 0`, `e_bfmi_min = 1.4263`.
- **Cluster-Grouped Yao Stacking (`elpd_proto_c_cluster`):** `USC = 0.796693` (`-2.2307`, 95% cluster-bootstrap CI `[0.0, 1.0]`), `LQ = 0.203307` (`-2.2402`, CI `[0.0, 0.438681]`), `LQL = 0.0` (`-2.2295`), `IndRep = 0.0` (`-2.2411`). Cell-line holdout sensitivity (`341` groups, 5 folds) yielded `-2.3067` (LQ) to `-2.3137` (USC).

Set A and Set B represent independent MCMC draws from the same fitted posterior, not external clinical validation.

---

## Section S3. Multi-Objective Search, Convex OAR-BED QP, & Lens 3 (R1)

Schedule optimization partitioned candidates strictly into primary (`<= 8.0 Gy/fx`) and exploratory (`> 8.0 Gy/fx`) domains, seeded from `57,855` Tier 1 Pareto schedules and archived in a `4,237,993`-row transactional `ScheduleVault` (`3,448,733` feasible, `789,260` rejected, `4,217,095` unique `schedule_id`s). NSGA-III hypervolume used `32,768`-point QMC Sobol estimation (`hv_se <= 0.000434`) and canonical SBX crossover; MAP-Elites rejected `0` infeasible seeds (`rejected_infeasible_seeds = 0`) across all 12 `(config, domain)` grids. A convex OAR-BED quadratic programming benchmark (`scipy.optimize.SLSQP`, fixed fraction count and total dose) achieved `VERIFIED_CONVEX_QP_FEASIBLE` (`kkt_residual = 0.0`, `hessian_min_eig >= 2.269`, `primal_violation <= 8e-10`) across all six configurations (**Supplementary Table S3**). Dynamic iso-effect comparisons (`60` rows) separated `ISO_TCP_EOT` from `ISO_SURVIVOR_BURDEN_LOG10_NSURV`.

---

## Section S4. Weekly Biologically Adaptive Simulation & Statistical Error Control (R3)

Paired virtual cohorts (`V = 2,000–2,143`, sized from discarded `V = 300` serial-aware pilots) simulated weekly adaptation via a `2,000`-particle Liu–West filter (`shrinkage = 0.98`) assimilating noisy tumour volume ($\sigma_V = 0.12$) and hypoxia ($\sigma_H = 0.35$) observations with heavy-tailed Student-$t_4$ errors and `10%` missing completely at random (MCAR) masking. Twelve joint temporal-plus-dose actions (`STD_*`, `ACCEL_*`, `BREAK_*`, `HYPO_FEWER_FX`, `EARLY_STOP`) were evaluated across all `2,000` particles under hard per-OAR and composite safety guards. Multi-organ toxicity events used correlated Gaussian copula sampling (`rho_event = 0.25`, `SIMULATED_CLINICAL_TOXICITY_EVENT_CORRELATED_COPULA`) with sensitivity sweeps across `rho_event in {0.0, 0.25, 0.50}` and exact Fréchet bounds. Error control is qualified as: `Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4`. Outer parameter sensitivity (`R = 50`) carries `SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`.

---

## Section S5. Global Sensitivity, LKB-Scoped LQL, & Geometry Validation (R4)

Joint 10-parameter Sobol decomposition (`sobol_joint_tumour_plus_oar`) propagated 8 tumour kinetic parameters plus 2 normal-tissue sensitivity axes (`oar_td50_mult_z`, `oar_t_half_z`) alongside fixed-OAR conditional Sobol (`sobol_tumour_conditional_fixed_oar`, `TUMOUR_KINETIC_CONTRIBUTION_AT_FIXED_NOMINAL_OAR_SURVIVAL`) and randomized-direction Morris screening (`p = 6`, `delta = 0.6`, `pos_step_frac = 0.55625`). LQL high-dose auditing (`scope_qualification: LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL`) tagged LKB OARs as `APPLICABLE_LKB_EQD2` (`uses_geff_approximation = true`) and logistic endpoints as `NOT_APPLICABLE_PHYSICAL_MEAN_DOSE_LOGISTIC` (`ntcp_lql = null`, `delta_lql_minus_lq = null`). External geometry validation on `167` unseen 3-OAR OpenKBP plans carries `EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`.

---

## Section S6. Supplementary Tables S1–S6

### Supplementary Table S1. Preregistration & Post-Registration Addenda Summary

| Item | Identifier / Scope | Rationale & Governance Effect |
| --- | --- | --- |
| Preregistered Protocol | RFIE v3.4.9a (`https://osf.io/b7nwa/overview?view_only=e0613d52f00c48328bf0b72456953c42`) | Fixed 6 non-pooled configurations, 16 NTCP specs, H1/H4 gates |
| `OSF_Deviation_001` | OpenKBP `N_min` (`100 -> 78` complete-contour cases) | Preserved 6-objective complete-contour parity; zero imputation; `N=167` 3-OAR isolated |
| `OSF_Deviation_002` | Matched `N = 31` HNSCC baseline-feasible cohort rule | Evaluated H1/H4 on `31` `S_std`-feasible OpenKBP plans; `N=47` reported separately |

### Supplementary Table S2. Two-Level NTCP Uncertainty Specification Classification

| Classification Tag | Count | Meaning & Scope |
| --- | ---: | --- |
| `PUBLISHED_95CI` | 6 | Literature 95% CIs (`TD50`, `m`, `n`) mapped to outer sensitivity |
| `PUBLISHED_SD_1D_68PCT_INTERVAL` | 1 | Literature 1-SD interval mapped to outer sensitivity |
| `PROVISIONAL_CV_ASSUMPTION` | 9 | Prespecified provisional CV assumptions (`PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`) |
| Total Registry Specs | 16 | `6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16` |

### Supplementary Table S3. Verified Convex OAR-BED Quadratic Programming Benchmark

| Clinical Scenario | Fixed $N_{\text{fx}}$ | Total Dose (Gy) | Convex LQ BED (Gy) | Min Hessian Eig | KKT Residual | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| HNSCC (Std OARs) | 35 | 70.0 | 84.00 | 5.873 | 0.0 | `VERIFIED_CONVEX_QP_FEASIBLE` |
| HNSCC (+Dysphagia) | 35 | 70.0 | 84.00 | 5.873 | 0.0 | `VERIFIED_CONVEX_QP_FEASIBLE` |
| NSCLC (RT-Alone) | 30 | 60.0 | 72.00 | 6.752 | 0.0 | `VERIFIED_CONVEX_QP_FEASIBLE` |
| NSCLC (Conc. CRT) | 30 | 60.0 | 72.00 | 6.703 | 0.0 | `VERIFIED_CONVEX_QP_FEASIBLE` |
| Localized Prostate | 39 | 78.0 | 164.67 | 2.269 | 0.0 | `VERIFIED_CONVEX_QP_FEASIBLE` |
| Glioblastoma | 30 | 60.0 | 75.00 | 17.750 | 0.0 | `VERIFIED_CONVEX_QP_FEASIBLE` |

### Supplementary Table S4. Joint 10-Parameter Sobol Total-Order ($S_{Ti}$) Top Drivers vs. Conditional 8-Parameter Fixed-OAR

| Site | Joint 10-Param Top 3 ($S_{Ti}$) | Conditional 8-Param Top 3 ($S_{Ti}$) | Morris `pos_step_frac` |
| --- | --- | --- | ---: |
| HNSCC (Std OARs) | $\alpha_s$ (`0.964`), $\rho_{\text{clon}}$ (`0.587`), $T_k$ (`0.279`) | $\alpha_s$ (`0.935`), $\rho_{\text{clon}}$ (`0.554`), $T_k$ (`0.262`) | 0.55625 |
| NSCLC (RT-Alone) | $\alpha_s$ (`0.792`), $\rho_{\text{clon}}$ (`0.590`), $T_k$ (`0.111`) | $\alpha_s$ (`0.847`), $\rho_{\text{clon}}$ (`0.556`), $T_k$ (`0.107`) | 0.55625 |
| Localized Prostate | $\beta_s$ (`0.790`), $\rho_{\text{clon}}$ (`0.377`), $\alpha_s$ (`0.349`) | $\beta_s$ (`0.797`), $\rho_{\text{clon}}$ (`0.394`), $\alpha_s$ (`0.333`) | 0.55625 |
| Glioblastoma | $\alpha_s$ (`1.001`), $\rho_{\text{clon}}$ (`0.819`), $\beta_s$ (`0.323`) | $\rho_{\text{clon}}$ (`0.735`), $\alpha_s$ (`0.632`), $\beta_s$ (`0.195`) | 0.55625 |

### Supplementary Table S5. Adaptive Composite Toxicity Sensitivity Across $\rho_{\text{event}}$ and Deterministic Threshold Breaches

| Clinical Scenario | $\rho=0.00$ (Std / Adapt) | $\rho=0.25$ (Std / Adapt) | $\rho=0.50$ (Std / Adapt) | Deterministic $\tau_O$ Breach (Std / Adapt) |
| --- | ---: | ---: | ---: | ---: |
| HNSCC (Std OARs) | 14.72% / 9.29% | 14.03% / 9.73% | 13.14% / 9.24% | 7.11% / 1.24% |
| NSCLC (RT-Alone) | 16.65% / 13.20% | 15.45% / 12.75% | 14.10% / 11.45% | 4.65% / 2.20% |
| Localized Prostate | 3.80% / 3.80% | 3.80% / 3.80% | 3.80% / 3.80% | 4.65% / 4.35% |
| Glioblastoma | 0.00% / 0.10% | 0.00% / 0.05% | 0.00% / 0.10% | 0.00% / 0.70% |

### Supplementary Table S6. Evidence-Linked Claim-to-Artifact Provenance Ledger

| Manuscript Claim | Authoritative Artifact | JSON / CSV Field Path |
| --- | --- | --- |
| `2,853` direct-SF records, `USC 79.7% / LQ 20.3%` | `results/phase4/phase4a_stacking_and_cv_summary.json` | `bayesian_models.n_calibration_points_direct_sf`, `models.*.stacking_weight` |
| Set A/B `H1b = 0.0`, `H1a` `99.9%` (`1A`), `98.8%` (`1B`) | `results/phase4/phase4a_h1b_h1a_setB_results.json` | `*.p_setB_h1b`, `*.p_setB_h1a_union`, `*.e_setB_delta_p_plus` |
| Matched-cohort BED, OAR EQD2/NTCP, daily SF | `manuscript/green_journal/clinical_schedule_metrics.json` | `configs.*.roles.*.{bed_time_adj_gy,max_oar_ntcp_pct,sf_trajectory}` |
| Adaptive `1A` (`9.73%`, `+0.218`), `2A` veto (`12.75%`) | `results/phase4/phase4b_h4_primary_safety_efficacy.json` | `sites.*.{hat_p_comp_mpc,median_delta_p_plus_vs_std,iut.log10_p_iut}` |
| Joint 10-param Sobol, Morris `0.55625` | `results/phase5/phase5_global_sensitivity.json` | `sites.*.sobol_joint_tumour_plus_oar`, `morris_delta_p_plus.pos_step_frac` |
| LKB-only LQL (`11.8%`/`12.6%` Prostate), `W_95/5` | `results/phase5/phase5_ntcp_lql_w95_5.json` | `lql_high_dose_oar_audit`, `w95_5_therapeutic_window` |
| External `N = 167` OpenKBP (`80.8%` vs `76.7%`) | `results/phase5/phase5_geometry_sensitivity.json` | `openkbp_n167_3oar.roles.*.{feasible_frac,mean_p_plus_indep}` |

---

## Section S7. Supplementary Figures S1–S4 Legends

- **Supplementary Figure S1 (`supp_s1_pareto_frontiers`):** Primary (`<= 8.0 Gy/fx`) Tier 1 vs. Tier 2 NSGA-III Pareto frontiers across all six configurations (`OTT` color scale, `h1b_champion`, `best_h1a`).
- **Supplementary Figure S2 (`supp_s2_lens2_lens3_mechanistic`):** Lens 2 `H2b` incomplete-repair crossover surface (`n = 108`) and Lens 3 dynamic iso-effect total-dose reductions.
- **Supplementary Figure S3 (`supp_s3_phase4a_calibration_h1`):** Protocol C cluster-grouped $\Delta\text{ELPD}$, Set B posterior dominance bars, and operating-point sensitivity across baseline TCP.
- **Supplementary Figure S4 (`supp_s4_phase5_sensitivity_suite`):** Phase 5 multi-panel technical audit (10-param Sobol, Level 2 prostate heterogeneity grid, LQL vs. LQ, and independent Tier B + `N = 167` geometry sensitivity).
