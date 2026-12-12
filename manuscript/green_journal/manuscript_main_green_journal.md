# Non-Uniform Temporal Radiotherapy Fractionation and Causal Adaptive Control Across Six Non-Pooled Clinical Configurations: A Preregistered *In Silico* Study (RFIE v3.4.9a)

> **Strict Non-Clinical Research-Only Disclaimer:** RFIE is an *in silico*, strictly hypothesis-generating computational study. No patient clinical trial or IRB data are used. Nothing in this manuscript or its accompanying software repository constitutes clinical treatment advice or is validated, approved, or intended for clinical decision-making, treatment planning, or patient care.

---

## Abstract

**Background and Purpose:** Uniform daily radiotherapy may be suboptimal when tumour repopulation, hypoxia, and normal-tissue repair evolve on distinct timescales. Under preregistered Protocol v3.4.9a (`https://osf.io/b7nwa/overview?view_only=e0613d52f00c48328bf0b72456953c42`), we evaluated non-uniform fractionation and adaptive control across six non-pooled clinical configurations (`1A_HNSCC_Pure`, `1B_HNSCC_Hybrid`, `2A_NSCLC_Belderbos_RT`, `2B_NSCLC_Huang_CRT`, `3_PROSTATE`, `4_GBM`).

**Materials and Methods:** A GPU Lea–Catcheside repair kernel and four-compartment hybrid impulse-ODE tumour model powered Tier 1 enumeration (`282,320` schedules) and Tier 2 NSGA-III/MAP-Elites optimization (`<= 8.0 Gy/fx` primary) across Pareto search, constant-BED crossover, and dynamic iso-TCP dose reduction. Bayesian calibration (`LQ`, `LQL`, `USC`, `IndRep`) used `3,133` photon *in vitro* records (Protocol A, `643` dated records `1972–2022`; Protocol C grouped CV), with independent Set A (`n = 1,000`) locking and Set B (`n = 1,000–3,000`) testing. Causal weekly particle-filter model predictive control (MPC; `256` particles, `sigma_obs = 0.12`) was evaluated in Hypothesis H4 (`V_site = 2,000–5,000`) using Intersection–Union Tests (IUT) and Holm adjustment.

**Results:** MCMC chains converged (`split_rhat_max <= 1.003`; `ess_min >= 1,825.2`; Set B `MCSE <= 0.008765`). Set B confirmed H1a dominance in `1A_HNSCC_Pure` (`1.0`) and `1B_HNSCC_Hybrid` (`0.992`), whereas strict H1b was `0.0` (`tau_O`-only `0.982333–0.999`). In H4 MPC, all four primary safety sites passed Holm (`alpha = 0.025`; `log10(p_IUT) = -10.6793` to `-5.4579`). Paired efficacy (`alpha = 0.05` Holm) was confirmed in `3_PROSTATE` (`+0.098525`, `p = 0.0`) and `1A_HNSCC_Pure` (`+0.063455`, `p = 8.91e-49`), not `2A_NSCLC_Belderbos_RT` (`p = 0.229`).

**Conclusion:** Non-uniform open-loop schedules and causal adaptive MPC improve *in silico* therapeutic indices in HNSCC and prostate configurations while exposing clear thoracic chemoradiation feasibility limits.

**Keywords:** Radiotherapy fractionation; Adaptive model predictive control; Radiobiology; Normal tissue complication probability; Bayesian calibration; *In silico* clinical modeling.

---

## 1. Introduction

Standard external-beam radiotherapy delivers equal daily doses on a five-day-per-week schedule. Although operationally standardized, uniform fractionation assumes that tumour radiosensitivity, hypoxic reoxygenation, accelerated repopulation, and normal-tissue sublethal damage repair remain stationary across a six- to eight-week treatment course. In reality, tumour clonogen repopulation accelerates after a site-specific kick-off time (`T_k`), hypoxic fractions dynamically reoxygenate as tumour burden shrinks, and organs at risk (OARs) exhibit heterogeneous repair half-times (`T_half_O`) and volume dependencies (`n`). Temporal modulation of fraction sizes and inter-fraction intervals has been proposed to exploit these kinetic asymmetries [1].

Despite encouraging mathematical prototypes [1], prior non-uniform fractionation studies have left four translational gaps unaddressed. First, schedules optimized under deterministic point estimates rarely propagate epistemic uncertainty in *in vitro* tumour survival kernels or OAR normal tissue complication probability (NTCP) parameters. Second, continuous-time incomplete repair during finite-duration irradiation or closely spaced fractions is frequently approximated by complete-repair linear-quadratic (LQ) formulas, potentially misestimating OAR tolerance at higher doses per fraction. Third, incompatible clinical endpoints and dosimetric cohorts are sometimes pooled, obscuring site-specific failure modes. Fourth, open-loop schedules cannot respond to inter-patient biological heterogeneity or noisy on-treatment tumour volume observations.

To address these gaps under strict confirmatory governance, we preregistered the Radiobiological Fractionation Intelligence Engine (RFIE, Protocol v3.4.9a; `https://osf.io/b7nwa/overview?view_only=e0613d52f00c48328bf0b72456953c42`) prior to outcome generation. RFIE evaluates non-uniform open-loop fractionation (Hypotheses H1a, H1b, H2a, H2b) and closed-loop causal particle-filter adaptive model predictive control (MPC; Hypothesis H4) across six strictly non-pooled clinical configurations spanning head-and-neck, lung, prostate, and glioblastoma radiotherapy. Here, we report the complete preregistered optimization, Bayesian calibration, adaptive control, and global sensitivity outcomes, emphasizing both positive confirmations and negative boundary conditions.

---

## 2. Materials and Methods

### 2.1 Six Non-Pooled Clinical Configurations and Data Governance

Six clinical configurations were modeled without cross-cohort pooling (**Table 1**, **Supplementary Table S1**). For head-and-neck squamous cell carcinoma (HNSCC), standard fractionation (`S_std`) was `70 Gy` in `35` fractions (`2.0 Gy/fx`, Monday–Friday over `7` weeks) [3]. Real multi-OAR dose-volume histograms (DVHs) were extracted from the OpenKBP training archive (`pt_1..pt_200`) [2]. Because `Larynx.csv` was present in `100/200` cases and complete four-OAR contours (`SpinalCord`, `Brainstem`, `Parotid`, `Larynx`) were present in `78/200` (`39.0%`) cases without imputation, preregistered deviation `OSF_Deviation_001` lowered the Gate 10 minimum from `100` to `78`, and `OSF_Deviation_002` restricted primary HNSCC confirmatory analysis (`1A_HNSCC_Pure`) to the `N = 31` cases feasible under `S_std` (`max OAR NTCP <= tau_O`). The `N = 47` `S_std`-infeasible cases and `N = 167` three-OAR cohort were archived strictly separately for sensitivity analyses (`EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`). Configuration `1B_HNSCC_Hybrid` augmented `1A_HNSCC_Pure` with a synthetic dysphagia logistic model (`swallowing_spcm_sgl`, `tau = 0.35`) [4] and was analyzed strictly separately.

For locally advanced non-small-cell lung cancer (NSCLC; `S_std = 60 Gy` in `30` fractions at `2.0 Gy/fx` over `6` weeks [6]), two non-pooled branches were defined using parametric Tier B DVHs across three sparing strata (`High`, `Moderate`, `Low`). Configuration `2A_NSCLC_Belderbos_RT` modeled acute esophagitis using the non-concurrent radiotherapy-alone Lyman–Kutcher–Burman (LKB) fit of Belderbos et al. (`tau = 0.30`) [5], explicitly tagged `model_conditional_cross_cohort_extrapolation` whenever compared against concurrent chemoradiotherapy standards [6]. Configuration `2B_NSCLC_Huang_CRT` modeled concurrent chemoradiotherapy acute esophagitis using the physical mean-dose logistic model of Huang et al. [7] with an analyst-selected cap `tau = 0.55` and was designated exploratory in H4. Localized intermediate-risk prostate (`3_PROSTATE`; `S_std = 78 Gy` in `39` fractions at `2.0 Gy/fx` [8]) included rectum, urinary bladder, and femoral heads with an empty serial central nervous system set (`M_s = empty`). Glioblastoma (`4_GBM`; `S_std = 60 Gy` in `30` fractions at `2.0 Gy/fx` [9]) included brainstem, optic pathway, and normal brain, and was designated safety-only in primary H4 due to exploratory absolute tumour control (`TCP_EoT`) priors.

### 2.2 Two-Level NTCP Sensitivity Framework

To prevent conflating published parameter uncertainty with unmeasured patient-level frailty, normal-tissue toxicity modeling separated two distinct levels (**Supplementary Table S1**). Across all `16` clinical OAR rows [4,5,7,10–14], outer epistemic parameter uncertainty followed the preregistered provenance mix: `6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16` (`PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR`). Inner patient-level biological heterogeneity was modeled via a Gaussian copula (`PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION`) with baseline frailty standard deviation `sigma_pat = 0.08`, logistic slope dispersion `sigma_logit = 0.40`, and inter-organ correlation `rho_pat = 0.25`.

### 2.3 Single-Owner GPU Radiobiology Physics and Three-Lens Optimization

All radiobiological equations were isolated in a single-owner PyTorch CUDA physics module (`src/rfie/physics/`) using a fused NVRTC FP64 CUDA kernel. Normal-tissue sublethal damage repair used an exact $O(n)$ Markovian Lea–Catcheside kernel incorporating finite-duration irradiation and arbitrary inter-fraction gaps (**Supplementary Section S1**). Tumour response was governed by a four-compartment hybrid impulse-ODE (`N_S` normoxic radiosensitive, `N_R` normoxic radioresistant, `N_H` hypoxic, and `N_D` sterilized doomed cells; carrying capacity `K_cap = 10 * N_0`) with event-split fourth-order Runge–Kutta integration at repopulation kick-off `T_k`.

Optimization (Phase 3) proceeded across two dose domains (`primary_le_8Gy`: `<= 8.0 Gy/fx`; `exploratory_gt_8Gy`: `> 8.0 Gy/fx`) and three experimental lenses (**Supplementary Section S2**, **Supplementary Table S2**):
1. **Lens 1 (Pareto Search):** Tier 1 exhaustive enumeration (`282,320` structured templates) seeded Tier 2 NSGA-III (`P = 512`, `5` seeds, `100–400` generations) and MAP-Elites (`800` cells), maximizing `TCP_EoT` (via monotonic `-log10(N_surv)`), minimizing each OAR NTCP, and minimizing overall treatment time (`OTT`).
2. **Lens 2 (H2b Constant-BED Crossover):** Evaluated `108` finite-duration parameter combinations against the complete-repair limit (`H2a`).
3. **Lens 3 (Dynamic Iso-TCP):** Solved for minimum total-dose scaling `lambda*` matching `S_std` `TCP_EoT` under dynamic reoxygenation and repopulation.

### 2.4 Domain-Separated Bayesian Survival Calibration and Set A / Set B Testing

*In vitro* clonogenic survival data were ingested strictly within the `in_vitro` evidence domain from PIDE, STOREDB, CLARIFi, and Matsui (2019), rejecting all high-LET particle/ion records and deduplicating by experiment identity and content hash to yield `3,133` strict photon-confirmed records (**Supplementary Section S3**, **Supplementary Table S3**). Four survival kernels—`LQ`, linear-quadratic-linear (`LQL`), universal survival curve (`USC`), and induced repair (`IndRep`)—were fitted via dense-Laplace preconditioned Adaptive Hamiltonian Monte Carlo (`4` chains, target acceptance `0.85`). Non-LQ kernels (`LQL`, `USC`, `IndRep`) carry explicit `uses_geff_approximation = True` provenance flags.

Out-of-sample predictive performance was evaluated under Protocol A expanding chronological splits (`643` records with verified publication years `1972–2022`; `2,490` undated records excluded) and Protocol C `5`-fold grouped cross-validation (`C1_C2_EXPERIMENT_AND_DOI_ONLY` fallback after tripartite author-cell-publication hub fraction `0.508458 > 0.25`, yielding `638` connected components). Posterior model weights were assigned via Yao (2018) Bayesian stacking.

Independent posterior draws (`Set A`: `n = 1,000`; `Set B`: `n = 1,000–3,000`) were sampled from the stacked posterior; Set A and Set B represent independent MCMC draws from the same fitted posterior rather than external clinical validation. Set A deterministically locked one single champion `S*_champ` (maximizing `E[P+_indep]`) for Hypothesis H1b and `K_eff = 5` candidate schedules for Hypothesis H1a (`<= 8.0 Gy/fx`). Set B evaluated H1b strict non-worsening (`all NTCP_O <= NTCP_O(S_std)` and `OTT <= OTT_std` and `TCP_EoT >= TCP_EoT(S_std)`), secondary `tau_O`-only feasibility, and H1a union dominance (`>= 0.95` posterior probability, Monte Carlo standard error `MCSE <= 0.010`), alongside Arm A (`p_base` operating-point) and Arm B (`N_0` scaling) sensitivity audits.

### 2.5 Causal Particle-Filter Adaptive MPC and Statistics

In Phase 4B, virtual patients underwent weekly noisy tumour volume observations `V_obs = V_true * exp(N(0, 0.12^2))` reflecting doomed-cell clearance (`N_D`) (**Supplementary Section S4**). A strictly causal GPU particle filter (`N_particles = 256`, systematic resampling at `ESS_pf < 128`) had zero access to latent patient parameters (`Z_pat`, `U_tox`) and selected weekly discrete dose multipliers `{0.75..1.15}` snapped to `0.25 Gy` in `[0.50, 8.00] Gy/fx` subject to population maximum-likelihood and Level 2 safety quantile guards (`p_OAR_pred <= tau_O`, `p_serial_pred <= min(0.005, p_serial_std + 0.002)`, `p_comp_pred <= min(0.085, p_comp_std + 0.005)`).

**Statistics:** All computations used Python `3.14.3` and PyTorch `float64` CUDA (`NVIDIA RTX 4060`). Cohort sizes (`V_site = 2,000–5,000`) were determined from a blinded pilot (`V_pilot = 300`, discarded prior to confirmatory runs; **Supplementary Table S4**). Primary H4 safety required passing a four-component Intersection–Union Test (`IUT`: C1 composite non-inferiority `Delta_NI = +0.02`, C2 composite cap `p_0 = 0.12`, C3 serial non-inferiority `Delta_serial = +0.010`, C4 serial cap `p_0 = 0.015`, plus absolute veto overrides `hat_p_comp > 0.10`, `hat_Delta_serial > +0.005`, `hat_p_serial > 0.010`) across the four primary sites using one-sided Holm step-down (`alpha = 0.025`). Error control is `"Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4"`. Primary efficacy across the three non-`4_GBM` primary sites (`1A`, `2A`, `3_PROSTATE`) used two-sided paired Wilcoxon signed-rank tests on `Delta P+_indep = P+_indep(MPC) - P+_indep(S_std)` with Holm adjustment (`alpha = 0.05`); `p < 0.05` after Holm correction was considered statistically significant. Secondary `R = 50` outer Level 1 replicates (`SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`) audited robustness without altering primary MLE verdicts. Global Saltelli–Jansen Sobol (`N_sobol = 512`) and Morris (`R_morris = 40`) sensitivity, Level 1 `4K x 4K` copula sweeps, LQL vs LQ high-dose OAR audits (`G_eff` approximation), `W_95/5` therapeutic window ratios, and geometry sensitivity (`V_geom = 2,000` independent Tier B; `N = 167` OpenKBP) were audited in Phase 5 (**Supplementary Section S5**).

---

## 3. Results

### 3.1 Phase 3 Multi-Lens Optimization and Phase 4A Calibration

Tier 2 NSGA-III converged or reached `400` generations across all six configurations (`2,555–2,559` Pareto solutions per domain; **Figure 1**, **Supplementary Table S2**). In Lens 2 (H2b), incomplete-repair crossover shifts spanned `[-197.97%, 114.10%]` across `108` parameter points (median `0.91%`, interquartile range `[-2.36%, 18.64%]`; **Figure 2A**). In Lens 3, dynamic iso-TCP optimization achieved median total-dose reductions of `1.3%–2.9%` and maximum reductions of `14.2%–43.3%` relative to `S_std` (`lambda* = 0.7204–0.8726`; **Figure 2B**).

In Phase 4A Bayesian calibration, Yao stacking assigned weight `1.00` to `IndRep` (`elpd_proto_c = -0.8976` vs `-0.9005` for `LQ`, corresponding to `+9.1` total ELPD units across `3,133` records; **Figure 3A**). All MCMC chains satisfied convergence gates (`split_rhat_max = 1.003` and `ess_min = 1,825.2` in Set A; `split_rhat_max = 1.0013` and `ess_min = 1,947.8` in Set B; maximum binary `MCSE = 0.008765 <= 0.010`; **Table 2**, **Supplementary Table S3**). In Set B (**Figure 3B**), strict H1a multi-objective dominance was confirmed in `1A_HNSCC_Pure` (`p_setB_h1a_union = 1.0`, `MCSE = 0.0`) and `1B_HNSCC_Hybrid` (`p_setB_h1a_union = 0.992`, `MCSE = 0.002817`), but was not confirmed in `2A_NSCLC_Belderbos_RT` (`0.1385`), `2B_NSCLC_Huang_CRT` (`0.1525` High/Moderate, `0.016` Low), `3_PROSTATE` (`0.639667`), or exploratory `4_GBM` (`0.007`). Single-champion H1b strict non-worsening was `0.0` (`NOT_CONFIRMED`) across every configuration because Set A `max E[P+_indep]` champions accepted marginal OAR NTCP increases within `tau_O` to maximize `TCP_EoT` (`secondary_p_h1b_tau_only = 0.999` in `1A`, `0.987` in `1B`, and `0.982333` in `3_PROSTATE`), yielding expected `Delta P+_indep` gains of `+0.344419`, `+0.331948`, and `+0.518413`, respectively. Arm A operating-point sensitivity (**Figure 3C**) demonstrated positive `E[Delta TCP]` across `p_base = 0.50–0.85` with `> 5%` clipping concentrated in `4_GBM` and high-`p_base` NSCLC strata.

### 3.2 Phase 4B Causal Adaptive MPC (Hypothesis H4)

In closed-loop adaptive MPC (**Table 3**, **Figure 4A–B**, **Supplementary Table S4**), all four primary safety sites passed one-sided Holm (`alpha = 0.025`): `2A_NSCLC_Belderbos_RT` (`V = 3,809`, `log10(p_IUT) = -10.6793`, composite toxicity `0.071410` vs `0.158834` for `S_std`), `3_PROSTATE` (`V = 2,000`, `log10(p_IUT) = -9.4137`, `0.0375` vs `0.0370`), `1A_HNSCC_Pure` (`V = 2,738`, `log10(p_IUT) = -7.1400`, `0.067933` vs `0.145362`), and safety-only `4_GBM` (`V = 2,000`, `log10(p_IUT) = -5.4579`, `0.0005` vs `0.0`). On paired efficacy (**Figure 4C**), adaptive MPC significantly improved `P+_indep` in `3_PROSTATE` (`median Delta P+ = +0.098525`, `p = 0.0`) and `1A_HNSCC_Pure` (`median Delta P+ = +0.063455`, `p = 8.91e-49`), whereas `2A_NSCLC_Belderbos_RT` showed no significant gain (`median Delta P+ = -0.0000`, `p = 0.229`).

Exploratory configurations revealed critical boundary conditions: `1B_HNSCC_Hybrid` passed safety (`log10(p_IUT) = -10.8922`, toxicity `0.075159` vs `0.224342`) by de-escalating dose, yielding negative median `Delta P+_indep` (`-0.182842`), while `2B_NSCLC_Huang_CRT` (`V = 5,000`) triggered the `> 10%` composite veto (`0.3870` vs `0.5286` `S_std`, `log10(p_IUT) = 0.0`). Secondary `R = 50` outer replicates (**Figure 4D**) passed `39/50` (`0.78`) in `1A`, `34/50` (`0.68`) in `2A`, `47/50` (`0.94`) in `3_PROSTATE`, `34/50` (`0.68`) in `4_GBM`, `43/50` (`0.86`) in `1B`, and `0/50` (`0.00`) in `2B`.

### 3.3 Phase 5 Global Sensitivity, LQL, `W_95/5`, and Geometry Audits

Saltelli–Jansen Sobol indices (**Figure 5A**, **Supplementary Table S5**) identified normoxic radiosensitivity `alpha_s` as the primary driver of `Delta P+_indep` in `1A_HNSCC_Pure` (`S_Ti = 0.880`) and `2A_NSCLC_Belderbos_RT` (`0.869`), quadratic sensitivity `beta_s` in `3_PROSTATE` (`0.752`), and clonogen density `rho_clon` in `4_GBM` (`0.882`). Level 1 `4K x 4K` copula sweeps across all `78` OpenKBP cases showed stable mean composite NTCP (`0.488–0.490` in `1A`, `0.021–0.028` in `3_PROSTATE`), while Level 2 prostate sensitivity (`sigma_logit = 0.40`) varied with patient frailty `sigma_pat` (`0.0160` at `sigma_pat = 0.0` to `0.0574` at `sigma_pat = 0.15`; **Figure 5B**). High-dose LQL vs LQ OAR divergence reached `max |Delta NTCP| = 0.117318` in exploratory `3_PROSTATE` (`10.25 Gy/fx`; **Figure 5C**) with zero feasibility flips across all six configurations. Therapeutic window ratios `W_95/5` were `0.64865` (`1A`), `0.622775` (`1B`), `0.632645` (`2A`), `0.897338` (`3_PROSTATE`), and `0.93026` (`4_GBM`), but `UNATTAINABLE_BASELINE_GT_5PCT` (`16.38% > 5%`) in `2B_NSCLC_Huang_CRT`. Geometry sensitivity audits (**Figure 5D**) showed `best_h1a` feasibility of `132/167` (`0.790`) vs `128/167` (`0.766`) for `S_std` in the separate `N = 167` three-OAR OpenKBP cohort.

---

## 4. Discussion

This preregistered *in silico* study demonstrates that temporal fractionation optimization and causal closed-loop adaptation yield reproducible therapeutic-window gains in head-and-neck and prostate radiotherapy configurations, while delineating clear biophysical and clinical boundaries in thoracic and glioblastoma settings. In `1A_HNSCC_Pure` and `1B_HNSCC_Hybrid`, accelerated non-uniform schedules countered late repopulation (`T_k ~ 28 days`) without exceeding `8.0 Gy/fx`, achieving `100%` and `99.2%` Set B posterior H1a dominance, respectively. Biologically, front-loading or accelerating fraction delivery prior to accelerated clonogen repopulation preserves tumour cell kill while exploiting inter-fraction and weekend intervals for sublethal damage repair in late-responding spinal cord, brainstem, parotid, and laryngeal tissues [3,11,13]. When weekly noisy volume feedback (`sigma_obs = 0.12`) was introduced in Phase 4B, causal particle-filter MPC halved composite OAR toxicity in `1A_HNSCC_Pure` (`0.067933` vs `0.145362`) while significantly improving `P+_indep` (`+0.063455`), demonstrating that real-time Bayesian state estimation can adaptively compensate for individual radiosensitivity heterogeneity without peeking at latent patient parameters.

In localized intermediate-risk prostate (`3_PROSTATE`), low tumour `alpha/beta` (`~1.5–2.0 Gy`) relative to late-responding rectum and bladder (`alpha/beta = 3.0 Gy`) favors modest hypofractionation up to `8.0 Gy/fx` [8,12]. Under closed-loop MPC, `3_PROSTATE` achieved both the largest paired efficacy gain (`+0.098525`) and the highest outer parameter robustness (`94%` across `R = 50` Level 1 replicates) while maintaining strict composite non-inferiority (`0.0375` vs `0.0370` for `S_std`). Notably, our LQL high-dose OAR audit (`max |Delta NTCP| = 0.117318` at `10.25 Gy/fx`) showed zero feasibility flips across all six configurations, although the magnitude of LQL-versus-LQ divergence above `8.0 Gy/fx` underscores why our primary confirmatory domain was restricted to `<= 8.0 Gy/fx` and why high-dose stereotactic regimens require explicit non-LQ validation.

Equally important are the negative and boundary findings mandated by our preregistered reporting framework. First, single-champion H1b strict non-worsening was `0.0` across all configurations because unconstrained `max E[P+_indep]` optimization favored steep `TCP_EoT` gains at the expense of slightly higher OAR NTCP within `tau_O`. Second, in `2B_NSCLC_Huang_CRT`, baseline zero-dose oesophageal risk (`16.38% > 5%`) rendered `W_95/5` unattainable and drove a `38.7%` composite toxicity veto even under conservative MPC, reflecting the steep physical mean-dose risk of concurrent thoracic chemoradiation [7]. Third, in `2A_NSCLC_Belderbos_RT`, adaptive MPC reduced composite esophagitis (`0.071410` vs `0.158834`) but did not improve paired efficacy (`p = 0.229`), indicating that open-loop or weekly volume-adapted modulation alone cannot overcome thoracic dose-volume bottlenecks when oesophageal and lung tolerances are tightly coupled [5,14]. Fourth, in `1B_HNSCC_Hybrid`, adding the dysphagia constraint (`tau = 0.35`) forced MPC dose de-escalation, illustrating the clinical trade-off between swallowing preservation and tumour control [4]. Together with prior sequential convex programming work [1], these findings highlight the necessity of multi-objective Pareto auditing (`K_eff = 5` H1a candidates) rather than relying on a single deterministic optimum.

Several methodological limitations constrain direct clinical extrapolation. All survival kernels were calibrated to *in vitro* clonogenic assays rather than human tumour control data, and Set A / Set B represent independent MCMC draws from the same posterior rather than external clinical validation. Non-LQ kernels (`LQL`, `USC`, `IndRep`) rely on `G_eff` approximations, and Level 2 patient-level frailty parameters (`sigma_pat = 0.08`, `sigma_logit = 0.40`, `rho_pat = 0.25`) remain provisional assumptions rather than fitted clinical posteriors. Furthermore, comparing `2A_NSCLC_Belderbos_RT` (radiotherapy alone) against KROG 09-03 chemoradiotherapy standards involves `model_conditional_cross_cohort_extrapolation`, `2B_NSCLC_Huang_CRT` relies on an analyst-selected `tau = 0.55`, and `4_GBM` efficacy remains exploratory. Finally, OpenKBP complete four-OAR contours were available in `78/200` cases (`OSF_Deviation_001`) with `31` `S_std`-feasible primary cases (`OSF_Deviation_002`), and synthetic Tier B DVHs were used for non-HNSCC sites. Before any prospective clinical translation, three steps are essential: (i) calibrating `alpha_s`, `beta_s`, and `rho_clon` priors—identified by Sobol sensitivity as dominant uncertainty drivers—against longitudinal clinical tumour-control cohorts; (ii) replacing synthetic volume observation models with prospective cone-beam CT or MRI-linac radiomic/volumetric biomarkers; and (iii) validating causal MPC dose-adaptation rules within prospective *in silico* clinical-trial emulators incorporating full three-dimensional voxelwise dose accumulation.

---

## Acknowledgements and Declarations

*Acknowledgements:* None.  
*Funding:* This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.  
*Declaration of Competing Interests:* None declared.  
*Declaration of Generative AI and AI-Assisted Technologies:* During the preparation of this work, the authors used AI-assisted coding and editorial tools to accelerate software verification, programmatic table generation, and manuscript formatting. After using these tools, the authors reviewed, verified against SHA-256-locked outputs, and edited all content and take full responsibility for the publication.  
*Data and Code Availability:* Preregistered protocol (`https://osf.io/b7nwa/overview?view_only=e0613d52f00c48328bf0b72456953c42`) and MIT-licensed reproducibility archive (`https://anonymous.4open.science/r/rfie-1473/`).

---

## References

1. Fu A, Gouw ZAR, Jeong J, Deasy JO. Optimal radiotherapy dose scheduling with variable fraction sizes and breaks via sequential mixed-integer convex programming. Phys Imaging Radiat Oncol 2026;39:101003.
2. Babier A, Zhang B, Mahmood R, Moore KL, Purdie TG, McNiven AL, et al. OpenKBP: The open-access knowledge-based planning grand challenge and automated treatment planning competition. Med Phys 2021;48(9):5549-61. https://github.com/ababier/open-kbp.
3. Tao Y, Auperin A, Sire C, Martin L, Khoury C, Maingon P, et al. Improved outcome by adding concurrent chemotherapy to cetuximab and radiotherapy for locally advanced head and neck carcinomas: Results of the GORTEC 2007-01 phase III randomized trial (GORTEC 2004-01 reference). Radiother Oncol 2020;150:18-25. https://doi.org/10.1016/j.radonc.2020.05.021.
4. Christianen ME, Schilstra C, Beetz I, Muijs CT, Chouvalova O, Burlage FR, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation: results of a prospective observational study. Radiother Oncol 2012;105(1):107-14. https://doi.org/10.1016/j.radonc.2011.08.009.
5. Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in non-small cell lung cancer patients after high dose conformal radiotherapy. Radiother Oncol 2005;75(2):157-64. https://doi.org/10.1016/j.radonc.2005.03.021.
6. Kim TH, et al. KROG 09-03 Trial. Int J Radiat Oncol Biol Phys 2023;115(4):873-85. https://doi.org/10.1016/j.ijrobp.2022.10.014.
7. Huang EX, Bradley JD, El Naqa I, et al. Modeling the risk of radiation-induced acute esophagitis for combined Washington University and RTOG trial 93-11 lung cancer patients. Int J Radiat Oncol Biol Phys 2012;82(5):1674-9. https://doi.org/10.1016/j.ijrobp.2011.02.052.
8. Catton CN, Lukka H, Gu CS, Martin JM, Supiot S, Chung PWM, et al. Randomized trial of a hypofractionated radiation regimen for the treatment of localized prostate cancer (PROFIT). J Clin Oncol 2017;35(17):1884-90. https://doi.org/10.1200/JCO.2016.71.7397.
9. Stupp R, Mason WP, van den Bent MJ, Weller M, Fisher B, Taphoorn MJ, et al. Radiotherapy plus concomitant and adjuvant temozolomide for glioblastoma. N Engl J Med 2005;352(10):987-96. https://doi.org/10.1056/NEJMoa043330.
10. Burman C, Kutcher GJ, Emami B, Goitein M. Fitting of normal tissue tolerance data to an analytic function. Int J Radiat Oncol Biol Phys 1991;21(1):123-35. https://doi.org/10.1016/0360-3016(91)90172-Z.
11. Dijkema T, Raaijmakers CP, Ten Haken RK, Roesink JM, Braam PM, Houweling AC, et al. Parotid gland function after radiotherapy: the combined Michigan and Utrecht experience. Int J Radiat Oncol Biol Phys 2010;78(2):449-53. https://doi.org/10.1016/j.ijrobp.2009.07.1708.
12. Rancati T, Fiorino C, Gagliardi G, Cattaneo GM, Sanguineti G, Borca VC, et al. Fitting late rectal bleeding data using different NTCP models: results from an Italian multi-centric study (AIROPROS0101). Int J Radiat Oncol Biol Phys 2009;75(2):508-15. https://doi.org/10.1016/j.ijrobp.2009.03.078.
13. Rancati T, Schwarz M, Allen AM, Feng F, Popovtzer A, Mittal B, et al. Radiation dose-volume effects in the larynx and pharynx. Int J Radiat Oncol Biol Phys 2010;76(3 Suppl):S64-9. https://doi.org/10.1016/j.ijrobp.2009.03.079.
14. Seppenwoolde Y, Lebesque JV, de Jaeger K, Belderbos JS, Boersma LJ, Schilstra C, et al. Comparing different NTCP models that predict the incidence of radiation pneumonitis. Int J Radiat Oncol Biol Phys 2003;55(3):724-35. https://doi.org/10.1016/S0360-3016(02)03986-X.

---

## Tables

### Table 1. Summary of Six Non-Pooled Clinical Configurations and Baseline Fractionation

| Config ID | Clinical Site & Context | Standard Schedule (`S_std`) | DVH Source & Cohort | Primary H4 Role | Key OAR Constraints (`tau_O`) |
| --- | --- | --- | --- | --- | --- |
| `1A_HNSCC_Pure` | HNSCC RT/CRT | `70 Gy / 35 fx` (`2.0 Gy/fx`) | OpenKBP `N = 31` matched (`OSF_Deviation_002`) | Confirmatory | Cord `0.01`, Brainstem `0.01`, Parotid `0.25`, Larynx `0.25` |
| `1B_HNSCC_Hybrid` | HNSCC + Dysphagia | `70 Gy / 35 fx` (`2.0 Gy/fx`) | OpenKBP `N = 31` + Synthetic SPCM/SGL | Exploratory | `1A` OARs + Swallowing (`0.35`) |
| `2A_NSCLC_Belderbos_RT` | Stage III NSCLC RT-alone | `60 Gy / 30 fx` (`2.0 Gy/fx`) | Parametric Tier B (`High/Mod/Low`) | Confirmatory (Safety & Efficacy) | Lungs `0.20`, Esophagus `0.30`, Cord `0.01`, Pericardium `0.05` |
| `2B_NSCLC_Huang_CRT` | Stage III NSCLC CRT | `60 Gy / 30 fx` (`2.0 Gy/fx`) | Parametric Tier B (`High/Mod/Low`) | Exploratory (`tau = 0.55`) | Lungs `0.20`, Esophagus CRT `0.55`, Cord `0.01`, Pericardium `0.05` |
| `3_PROSTATE` | Localized Prostate | `78 Gy / 39 fx` (`2.0 Gy/fx`) | Parametric Tier B (`M_s` empty) | Confirmatory | Rectum `0.15`, Bladder `0.15`, Femoral Heads `0.05` |
| `4_GBM` | Post-resection GBM | `60 Gy / 30 fx` (`2.0 Gy/fx`) | Parametric Tier B | Safety-only | Brainstem `0.01`, Optic `0.01`, Normal Brain `0.05` |

### Table 2. Phase 4A Posterior Confirmation (`Set B`) Across Configurations and Strata

| Config-Stratum | Role | `N_B` | `P(H1b strict)` | `P(H1b tau-only)` | `P(H1a union)` | `MCSE(H1a)` | `H1a Confirmed` | `E[Delta P+]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `1A_HNSCC_Pure` | Confirmatory | 1,000 | 0.000 | 0.999000 | 1.000000 | 0.000000 | True | +0.344419 |
| `1B_HNSCC_Hybrid` | Confirmatory | 1,000 | 0.000 | 0.987000 | 0.992000 | 0.002817 | True | +0.331948 |
| `2A_NSCLC_Belderbos_RT` | Confirmatory | 2,000 | 0.000 | 0.845500 | 0.138500 | 0.007724 | False | +0.323959 |
| `2B_NSCLC_Huang_CRT (High)` | Confirmatory | 2,000 | 0.000 | 0.799000 | 0.152500 | 0.008039 | False | +0.221615 |
| `2B_NSCLC_Huang_CRT (Mod)` | Confirmatory | 2,000 | 0.000 | 0.782500 | 0.152500 | 0.008039 | False | +0.151296 |
| `2B_NSCLC_Huang_CRT (Low)` | Confirmatory | 1,000 | 0.000 | 0.022000 | 0.016000 | 0.003968 | False | +0.000471 |
| `3_PROSTATE` | Confirmatory | 3,000 | 0.000 | 0.982333 | 0.639667 | 0.008765 | False | +0.518413 |
| `4_GBM` | Exploratory | 1,000 | 0.000 | 0.530000 | 0.007000 | 0.002636 | False | +0.145891 |

### Table 3. Phase 4B Hypothesis H4 Causal Adaptive MPC Safety and Efficacy Summary

| Cohort | `V_site` | `p_comp (S_std)` | `p_comp (MPC)` | `log10(p_IUT)` | Safety Holm (`alpha = 0.025`) | Median `Delta P+ vs S_std` | Wilcoxon `p` | Efficacy Holm (`alpha = 0.05`) | `R = 50` Pass |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: |
| `1A_HNSCC_Pure` | 2,738 | 0.145362 | 0.067933 | -7.1400 | Pass | +0.063455 | 8.91e-49 | Pass | 0.78 |
| `2A_NSCLC_Belderbos_RT` | 3,809 | 0.158834 | 0.071410 | -10.6793 | Pass | -0.000000 | 0.229 | Fail | 0.68 |
| `3_PROSTATE` | 2,000 | 0.037000 | 0.037500 | -9.4137 | Pass | +0.098525 | 0.0 | Pass | 0.94 |
| `4_GBM` | 2,000 | 0.000000 | 0.000500 | -5.4579 | Pass | 0.000000 | — | Safety-only | 0.68 |
| `1B_HNSCC_Hybrid` | 4,404 | 0.224342 | 0.075159 | -10.8922 | Exploratory | -0.182842 | — | Exploratory | 0.86 |
| `2B_NSCLC_Huang_CRT` | 5,000 | 0.528600 | 0.387000 | 0.0000 | Exploratory (Veto) | 0.000000 | — | Exploratory | 0.00 |

---

## Figure Legends

- **Figure 1.** Primary (`<= 8.0 Gy/fx`) Pareto frontiers across all six non-pooled configurations comparing Tier 1 templates (light blue) and Tier 2 NSGA-III fronts (colored by overall treatment time, `OTT`), with dashed `S_std` OAR thresholds, locked `h1b_champion` (vermilion star), and locked `best_h1a` (black diamond).
- **Figure 2.** Mechanistic fractionation analyses: (A) Lens 2 H2b incomplete-repair crossover shift distribution (`n = 108` grid points, median `0.91%`); (B) Lens 3 dynamic iso-TCP median and maximum total-dose reduction relative to `S_std` across all six configurations.
- **Figure 3.** Phase 4A Bayesian calibration and posterior confirmation: (A) Protocol C total `Delta ELPD` relative to `LQ` (`N = 3,133`) and Yao stacking weights (`IndRep w = 1.00`); (B) Set B posterior confirmation probabilities against the `0.95` threshold; (C) Arm A operating-point `E[Delta TCP]` across baseline `p_base` (`0.50–0.85`), with hollow markers indicating `> 5%` clipping.
- **Figure 4.** Phase 4B Hypothesis H4 causal adaptive MPC outcomes across confirmatory primary (`1A, 2A, 3, 4`) and exploratory (`1B, 2B`) configurations: (A) composite toxicity (`S_std` vs MPC, `10%` veto); (B) unrounded `log10(p_s^IUT)` vs Holm Step 1 (`-2.204`); (C) paired efficacy median `Delta P+_indep` (`*` denotes Holm-confirmed significance); (D) secondary `R = 50` outer sensitivity pass fraction.
- **Figure 5.** Phase 5 global sensitivity and robustness suite: (A) Sobol total-order (`S_Ti`) heatmap across four primary sites and eight kinetic parameters; (B) Level 2 prostate composite NTCP across frailty `sigma_pat` and correlation `rho_pat` (`sigma_logit = 0.40`); (C) LQL vs LQ maximum `|Delta NTCP|` by dose domain (`G_eff` approximation); (D) geometry sensitivity cap feasibility across independent Tier B (`V = 2,000`) and separate `N = 167` three-OAR OpenKBP cohorts.
