# Exploring Non-Uniform Temporal Fractionation and Biologically Adaptive Radiotherapy Across Four Solid Tumours: A Preregistered Multi-Site In Silico Study

**Short Running Title:** Non-Uniform & Adaptive Radiotherapy In Silico

---

## Abstract

**Background and Purpose:** Standard radiotherapy delivers uniform 2.0 Gy weekday fractions despite dynamic repair, repopulation, and hypoxia. We preregistered an *in silico* framework to evaluate whether model-derived non-uniform fractionation and weekly adaptive radiotherapy improve tumour control ($\mathrm{TCP}_{\mathrm{EoT}}$) relative to normal-tissue complication probability ($\mathrm{NTCP}_O$) across four solid tumours.

**Materials and Methods:** Six non-pooled configurations (HNSCC standard, HNSCC+dysphagia, NSCLC [KROG 09-03 tumour context with Belderbos non-concurrent LKB oesophagus], NSCLC concurrent CRT, localized prostate, glioblastoma) were evaluated using 31 standard-feasible OpenKBP plans and synthetic DVHs under study-defined limits $\tau_O$. Four survival models (`LQ`, `LQL`, `USC`, `IndRep`) were fitted to 2,853 *in vitro* photon records via HMC ($\hat{R} \le 1.0008$) and combined by experiment-clustered stacking. Locked open-loop candidates (`best_h1a`, `h1b_champion`) and a 2,000-particle adaptive controller were tested against standard uniform schedules ($V = 2{,}000\text{–}5{,}000$).

**Results:** Single-champion non-worsening (`H1b`) was $0\%$ across all configurations. Portfolio-union dominance (`H1a`) reached $99.88\%$ in HNSCC standard ($E[\Delta P^+_{\mathrm{indep}}] = +0.3036$ `best_h1a`; $+0.3431$ `h1b_champion`) and $98.92\%$ in HNSCC+dysphagia ($+0.1796$ vs $+0.2309$). Under weekly adaptive delivery, all four primary safety cohorts passed Holm-adjusted safety ($\alpha = 0.025$); composite toxicity decreased in four settings, remained unchanged in prostate ($3.80\%$), and rose slightly in glioblastoma ($0.00\%$ to $0.05\%$). The three-site efficacy family failed globally because NSCLC required protective de-escalation ($33.2\%$ fallback, median $\Delta P^+_{\mathrm{indep}} = 0.0000$), whereas HNSCC ($+0.1065$) and prostate ($+0.1558$) achieved confirmed paired gains.

**Conclusion:** Within this hypothesis-generating model, non-uniform and adaptive schedules yield site-specific gains in HNSCC and prostate, bounded by oesophageal constraints in NSCLC.

**Keywords:** Radiotherapy fractionation; Biologically adaptive radiotherapy; Normal tissue complication probability; Tumour control probability; In silico clinical trial; Bayesian model stacking

---

## 1. Introduction

For nearly a century, curative external-beam radiotherapy has defaulted to uniform daily fractions of 1.8–2.0 Gy delivered Monday through Friday [1,2]. Yet clinical trials of altered fractionation—including accelerated and hyperfractionated head and neck squamous cell carcinoma (HNSCC) schedules such as GORTEC 2004-01 [3] and RTOG 9003 [4], as well as hypofractionated prostate regimens [5]—demonstrate that modifying fraction size and inter-fraction timing alters tumour control and late normal-tissue toxicity. Mechanistically, uniform daily dosing does not explicitly exploit dynamic changes in sublethal DNA damage repair ($T_{1/2}$), accelerated clonogen repopulation after lag $T_k$, hypoxic reoxygenation, tumour-versus-normal $\alpha/\beta$ differentials, clonogen burden ($\rho_{\mathrm{clon}}$), and organ-at-risk (OAR) dose–volume tolerance ($\tau_O$) [1,6,7].

Mathematically, temporal dose modulation has been formulated as optimal control over tumour LQ/repopulation dynamics [8,9]. However, prior theoretical studies have rarely been tested simultaneously across multiple tumour sites with realistic three-dimensional (3D) OAR dose–volume histograms (DVHs), multi-model radiobiological uncertainty, strict non-pooling of clinical cohorts, and noisy non-clairvoyant weekly adaptive feedback. Moreover, translating optimization outputs into practice requires inspecting day-by-day treatment calendars, exact OAR equivalent doses in 2 Gy fractions ($\mathrm{EQD2}$), and failure modes when normal-tissue limits bind.

In this preregistered, hypothesis-generating *in silico* study (preregistered protocol locked prior to execution; anonymized protocol package provided in the blinded supplementary archive and full public OSF registration link provided on the Title Page for editorial verification), we evaluate two complementary questions across four solid tumours (HNSCC, non-small cell lung cancer [NSCLC], localized prostate cancer, and glioblastoma [GBM]):
1. **Open-loop temporal modulation:** Within a restricted finite schedule benchmark ($\le 8.0\text{ Gy/fx}$, overall treatment time $\mathrm{OTT} \le 56\text{ d}$, minimum inter-fraction gap $\ge 4.0\text{ h}$), can model-derived non-uniform schedules increase an independence-based composite therapeutic score ($P^+_{\mathrm{indep}} = \mathrm{TCP}_{\mathrm{EoT}} \times \prod_O (1 - \mathrm{NTCP}_O)$) over standard uniform fractionation without worsening OAR risk?
2. **Weekly biologically adaptive delivery:** When individual virtual patients exhibit noisy weekly tumour volume and hypoxia observations alongside latent parameter heterogeneity, can a causal particle-filter controller improve $P^+_{\mathrm{indep}}$ while satisfying a strict composite toxicity cap ($\le 10\%$) and non-inferiority margin ($\Delta_{\mathrm{NI}} = +0.02$)?

To keep all scope boundaries transparent, RFIE v3.4.9a explicitly models DNA damage repair, accelerated repopulation, hypoxia/reoxygenation, intrinsic radiosensitivity, clonogen burden, and OAR dose–volume tolerance, whereas cell-cycle redistribution and immune reactivation (the sixth "R" of radiobiology [10]) are **not** explicitly modelled. All results are strictly computational and are not clinical treatment prescriptions.

---

## 2. Materials and Methods

### 2.1 Study Design and Six Non-Pooled Configurations
Six clinical configurations were evaluated **strictly without pooling** (Table 1; Figure 1):
- **HNSCC Standard (`1A_HNSCC_Pure`, 6 objectives):** Evaluated across $N = 31$ standard-feasible (`S_std`: 70 Gy in 35 fractions) head-and-neck IMRT plans from the OpenKBP (`CC-BY-4.0`) training cohort [11], following a timestamped post-registration addendum (`OSF_Deviation_002`) after observing that only 78/200 OpenKBP cases had complete 4-OAR contours (`OSF_Deviation_001`) and 31/78 were feasible under `S_std`. OARs: spinal cord, brainstem, contralateral parotid, and larynx (all Lyman–Kutcher–Burman [LKB] [12]).
- **HNSCC+Dysphagia (`1B_HNSCC_Hybrid`, 7 objectives, exploratory):** Adds a physical-dose logistic dysphagia endpoint (`swallowing_spcm_sgl`, Christianen et al. [13]) using synthetic Tier B DVH archetypes for superior pharyngeal constrictor muscle (SPCM) and supraglottic larynx (SGL).
- **NSCLC RT-Alone (`2A_NSCLC_Belderbos_RT`, 6 objectives):** Pairs the KROG 09-03 concurrent-chemoradiotherapy tumour kinetics context [14] with the Belderbos et al. [15] non-concurrent LKB oesophagus model ($n = 119$: 74 RT-alone + 45 sequential CRT; cross-cohort extrapolation explicitly flagged), plus normal lungs, spinal cord, and pericardium.
- **NSCLC Concurrent CRT (`2B_NSCLC_Huang_CRT`, 6 objectives, exploratory):** Uses the Huang et al. [16] physical-dose logistic acute oesophageal toxicity model under concurrent CRT across three synthetic lung/oesophagus sparing strata (`High`, `Moderate`, `Low`).
- **Localized Prostate (`3_PROSTATE`, 5 objectives):** Low $\alpha/\beta = 1.8\text{ Gy}$ [5,17] against rectum, urinary bladder, and femoral heads (LKB; zero serial cord/brainstem objectives).
- **Glioblastoma (`4_GBM`, 5 objectives):** High clonogen burden and rapid repopulation against brainstem, optic pathway, and normal brain (LKB; safety-only cohort in Phase 4B).

**Table 1.** Summary of the six non-pooled tumour configurations, standard reference regimens, and study-defined computational NTCP limits ($\tau_O$).

| Configuration | Role | Tumour $\alpha/\beta$ (Gy) | $T_k$ (d) | Standard (`S_std`) | Limiting OAR ($\tau_O$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| HNSCC Standard (`1A`) | Primary | 10.0 | 28.0 | 70 Gy / 35 fx (47 d) | Larynx / Parotid ($25\%$), Cord/Stem ($1\%$) |
| HNSCC+Dysphagia (`1B`) | Exploratory | 10.0 | 28.0 | 70 Gy / 35 fx (47 d) | SPCM/SGL Dysphagia ($25\%$, logistic) |
| NSCLC (`2A`, KROG/Belderbos) | Primary | 10.0 | 28.0 | 60 Gy / 30 fx (40 d) | Oesophagus ($25\%$), Lungs ($15\%$), Cord ($1\%$) |
| NSCLC Conc. CRT (`2B`, Huang) | Exploratory | 10.0 | 28.0 | 60 Gy / 30 fx (40 d) | Oesophagus ($25\%$, physical-dose logistic) |
| Prostate (`3_PROSTATE`) | Primary | 1.8 | 28.0 | 78 Gy / 39 fx (53 d) | Rectum ($20\%$), Bladder ($25\%$), Femoral ($5\%$) |
| Glioblastoma (`4_GBM`) | Primary (Safety-only) | 8.0 | 21.0 | 60 Gy / 30 fx (40 d) | Brainstem ($5\%$), Optic ($1\%$), Brain ($5\%$) |

### 2.2 Mechanistic Tumour and Normal-Tissue Models
Tumour clonogen survival was simulated via a 4-state hybrid impulse–ordinary differential equation (ODE) model tracking normoxic radiosensitive ($N_s$), hypoxic ($N_h$), repair-resistant ($N_r$), and dead/lysed ($N_d$) compartments with oxygen enhancement ratio ($\mathrm{OER}$), Markov incomplete sublethal repair ($T_{1/2}$), and post-lag exponential repopulation ($\lambda_{\mathrm{repop}}$ after $T_k$). End-of-treatment tumour control was $\mathrm{TCP}_{\mathrm{EoT}} = \exp(-N_{\mathrm{surv}})$, with $\log_{10}(N_{\mathrm{surv}})$ retained as a monotonic tie-breaker where $\mathrm{TCP}_{\mathrm{EoT}}$ underflows near zero (`2A`, `2B`, `4_GBM`).

For LKB OAR endpoints, exact per-bin generalized equivalent uniform dose ($\mathrm{gEUD}$) and **exact per-bin DVH-averaged $\mathrm{EQD2}_k$** were computed from the Markov Lea–Catcheside repair kernel ($Q_{\mathrm{eff}}$) across all 20 DVH bins:
$$\mathrm{EQD2}_k = \frac{s_k D + s_k^2 Q_{\mathrm{eff}} / \rho_O}{1 + 2 / \rho_O}$$
averaged by bin volume $v_k$ for parallel/mixed OARs and maximized over active bins for serial OARs. For physical-dose logistic endpoints (`swallowing_spcm_sgl`, `esophagus_acute_crt_huang2012`), `EQD2` is not defined (`null`) and physical mean dose (Gy) is reported directly. Study-defined computational limits $\tau_O$ reflect a composite of outer uncertainty sources (`6` published 95% confidence intervals, `1` published 68% standard-deviation interval, and `9` provisional coefficient-of-variation assumptions) and are not regulatory clinical tolerances.

### 2.3 Multi-Tier Schedule Search and Analytical Lenses
Tier 1 exhaustively enumerated $282{,}320$ schedules across three predefined template families, exporting $57{,}855$ Pareto seeds (`tier1_pareto_seeds.parquet`). Tier 2 ran 5-seed constrained NSGA-III ($P = 512$, Sobol QMC hypervolume stopping criterion), 200,000-evaluation MAP-Elites archives, a restricted fixed-$n$ fixed-total-dose convex OAR-BED quadratic programming (QP) sanity benchmark (using exact DVH $E[s^2]$ with post-rounding primal and KKT verification), and two analytical lenses:
- **Lens 2 (`H2b`):** Evaluated why repeating weekday modulation (`[4,2,2,1,1]`) spares OARs in low-$\alpha/\beta$ prostate ($s_O^* = 2.00$) while failing in high-$\alpha/\beta$ tumours ($s_O^* = 0.30$).
- **Lens 3 (`W95/5` & dynamic iso-TCP):** Computed dynamic iso-TCP scaling factors ($\lambda^*$) across 60 benchmark pairs, separating OAR feasibility from schedule-bound feasibility (`d in [0.50, 8.00] Gy`, `OTT <= 56 d`, `gap >= 4.0 h`).

### 2.4 Bayesian In Vitro Calibration and Set A / Set B Posterior Evaluation
Four survival models (`LQ`, `LQL`, `USC`, `IndRep`, where `LQL`, `USC`, and `IndRep` use a $G_{\mathrm{eff}}$ approximation) were fitted to $2{,}853$ direct surviving-fraction records (`PIDE` photon-only + `STOREDB` HRS/IRR; `3,133` strict photon records overall) using 4-chain adaptive Hamiltonian Monte Carlo (HMC) with an experiment-clustered Sherman–Morrison likelihood. Because `0` records carried verified publication years, Protocol A chronological cross-validation (CV) was skipped; generalization was assessed via experiment-clustered CV (`Protocol C`) and a 341-cell-line holdout.

Stacked posterior draws were split deterministically into **Set A** (2,400 draws used to lock `h1b_champion` and `best_h1a` candidates *before* unblinding) and **Set B** (2,400 independent MCMC draws from the same fitted posterior; *not* external clinical validation). We evaluated both `H1b` (single-champion strict non-worsening across all OARs simultaneously) and `H1a` (portfolio-level existential union across $K$ locked candidates).

### 2.5 Weekly Biologically Adaptive MPC Trial Simulation
Virtual patient cohorts ($V = 2{,}000\text{–}5{,}000$; $N_{\mathrm{particles}} = 2{,}000$ per patient; VRAM-chunked at $\le 500$ patients/chunk) were drawn from the Phase 4A experiment-clustered stacked posterior (`808 USC / 192 LQ`), paired with provisional site-specific kinetic priors (informed partly by an *in vitro* $\alpha$ bridge) and Level 2 patient-level OAR random effects. Weekly observations of tumour burden and hypoxic fraction included Student-$t$ ($\nu = 4$) noise and $10\%$ missingness completely at random. A causal Liu–West particle filter selected weekly remaining-horizon temporal + dose actions (`STD_0.80..1.10`, `ACCEL_*`, `BREAK_*`, `HYPO_FEWER_FX`, `EARLY_STOP`) subject to a 1,024-point Sobol Gaussian-copula correlated predictive guard ($\rho_{\mathrm{event}} = 0.25$) and protective de-escalation fallback. Primary inference used intersection–union tests (IUT) with Holm adjustment across 4 safety cohorts ($\alpha = 0.025$) and 3 efficacy cohorts ($\alpha = 0.05$), using tie-corrected asymptotic normal Wilcoxon tests for paired $\Delta P^+_{\mathrm{indep}}$.

---

## 3. Results

### 3.1 Tier 2 Search, Convex Sanity Benchmark, and Analytical Lenses
All six configurations converged cleanly in Tier 2 NSGA-III (`2,559–2,560` feasible elites per primary domain; Table S1). The restricted convex OAR-BED QP benchmark confirmed post-rounding primal violation $= 0.0$, KKT residual $= 0.0$, and strictly positive Hessian eigenvalues ($2.92\text{–}25.43$) across all six configurations (`S_std` equal-dose sanity check). In Lens 3, $60/60$ scaled schedules remained OAR-feasible while $52/60$ satisfied all temporal/dose schedule bounds (`8` exceeded `8.0 Gy/fx` or `56 d` OTT).

Model-derived candidate schedules clustered into four reproducible clinical archetypes (Figure 2): (1) **accelerated escalating BID** in `1A_HNSCC_Pure`, `2A_NSCLC_Belderbos_RT`, and `4_GBM` to counter accelerated repopulation ($T_k$); (2) **moderately hypofractionated weekday schedules** (`20–25 fx`) in `1B_HNSCC_Hybrid` when physical-dose dysphagia constraints penalize high total dose; (3) **spaced escalating 7-fraction hypofractionation** in `3_PROSTATE` (`best_h1a`: 38.5 Gy / 7 fx over 35.7 d) exploiting $\alpha/\beta = 1.8\text{ Gy} < \alpha/\beta_{\mathrm{rectum}} = 3.0\text{ Gy}$; and (4) **weekly adaptive modulation** (Section 3.3). Exact per-bin DVH LKB EQD2 and surviving-fraction trajectories are shown in Figure 3.

### 3.2 Bayesian Calibration and Open-Loop Set B Evaluation
All four HMC models met strict convergence ($\hat{R}_{\max} = 1.0008 \le 1.01$, minimum bulk $\mathrm{ESS} = 2{,}400.0 \ge 1{,}000$, tail $\mathrm{ESS} = 1{,}618.8$, $0$ divergences). Experiment-clustered stacking assigned weights of `USC` $79.7\%$ (95% cluster-bootstrap CI $0.0\%\text{–}100.0\%$), `LQ` $20.3\%$ ($0.0\%\text{–}43.9\%$), `LQL` $0.0\%$ ($0.0\%\text{–}91.5\%$), and `IndRep` $0.0\%$ ($0.0\%\text{–}32.1\%$), demonstrating substantial model-selection uncertainty rather than decisive superiority of any single model.

On Set B (Table 2), single-champion strict non-worsening (`H1b`) was **$0.0\%$** across all eight configuration-strata because individual posterior draws shifted OAR/tumour trade-offs slightly across candidates. By contrast, portfolio-union dominance (`H1a`) was confirmed in `1A_HNSCC_Pure` ($99.88\%$, $\mathrm{MCSE} = 0.0008$; `best_h1a` $E[\Delta P^+_{\mathrm{indep}}] = +0.3036$, `h1b_champion` $+0.3431$) and `1B_HNSCC_Hybrid` ($98.92\%$; `best_h1a` $+0.1796$, `h1b_champion` $+0.2309$), whereas `3_PROSTATE` ($69.13\%$), `2A_NSCLC_Belderbos_RT` ($22.08\%$), `2B_NSCLC_Huang_CRT` ($0.0\%\text{–}13.75\%$), and `4_GBM` ($0.25\%$) did not reach the $95\%$ threshold.

**Table 2.** Open-loop Set B confirmatory verdicts and role-matched expected gains (`best_h1a` vs `h1b_champion` reported strictly separately).

| Config-Stratum | Role | $P(\mathrm{H1b})$ | $P(\mathrm{H1a\ union})$ | `best_h1a` $E[\Delta P^+_{\mathrm{indep}}]$ | `h1b_champion` $E[\Delta P^+_{\mathrm{indep}}]$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1A_HNSCC_Pure` | Primary | 0.0000 | **0.9988** | +0.3036 | +0.3431 |
| `1B_HNSCC_Hybrid` | Exploratory | 0.0000 | **0.9892** | +0.1796 | +0.2309 |
| `2A_NSCLC_Belderbos_RT` | Primary | 0.0000 | 0.2208 | +0.0189 | +0.4445 |
| `2B_NSCLC_Huang_CRT` (High) | Exploratory | 0.0000 | 0.1375 | +0.0053 | +0.2530 |
| `2B_NSCLC_Huang_CRT` (Mod) | Exploratory | 0.0000 | 0.1375 | +0.0042 | +0.1717 |
| `2B_NSCLC_Huang_CRT` (Low) | Exploratory | 0.0000 | 0.0000 | +0.0000 | +0.0000 |
| `3_PROSTATE` | Primary | 0.0000 | 0.6913 | +0.1696 | +0.5291 |
| `4_GBM` | Primary | 0.0000 | 0.0025 | +0.0001 | +0.0966 |

### 3.3 Weekly Biologically Adaptive MPC Outcomes
Under weekly adaptive delivery (Table 3, Figure 4), composite toxicity decreased in four settings (`1A`: $13.86\% \to 7.25\%$; `2A`: $15.12\% \to 8.50\%$; `1B`: $21.12\% \to 7.90\%$; `2B`: $52.42\% \to 42.76\%$), remained unchanged in `3_PROSTATE` ($3.80\% \to 3.80\%$), and increased marginally in `4_GBM` ($0.00\% \to 0.05\%$). All four primary safety cohorts passed Holm-adjusted safety ($\alpha = 0.025$; $\log_{10} p_{\mathrm{IUT}} \le -5.01$, zero vetoes).

However, the three-site primary efficacy family **failed globally** (`all_3_efficacy_family_passed = False`): in `2A_NSCLC_Belderbos_RT`, maintaining composite toxicity below $10\%$ forced protective de-escalation on $33.2\%$ of weekly decisions, yielding median paired $\Delta P^+_{\mathrm{indep}} = 0.0000$ (non-significant). Confirmed paired gains occurred in `1A_HNSCC_Pure` ($+0.1065$, $\log_{10} p_W = -105.09$) and `3_PROSTATE` ($+0.1558$, $\log_{10} p_W = -315.58$). Exploratory `1B_HNSCC_Hybrid` reduced toxicity at the expense of tumour control ($\Delta P^+_{\mathrm{indep}} = -0.0895$), and `2B_NSCLC_Huang_CRT` remained safety-vetoed ($42.76\%$ vs $10\%$ cap) despite $100\%$ protective `STD_0.80` de-escalation.

**Table 3.** Phase 4B weekly biologically adaptive MPC safety and paired efficacy outcomes (`V = 2,000–5,000`, `N_p = 2,000`).

| Cohort ($V$) | $\hat{p}_{\mathrm{comp,std}}$ | $\hat{p}_{\mathrm{comp,mpc}}$ | $\log_{10} p_{\mathrm{IUT}}$ | Safety Holm | Med $\Delta P^+_{\mathrm{indep}}$ | Efficacy Holm |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1A_HNSCC_Pure` (4,000) | 13.86% | 7.25% | $-6.87$ | Pass | **+0.1065** | Pass |
| `2A_NSCLC_Belderbos_RT` (2,000) | 15.12% | 8.50% | $-9.68$ | Pass | 0.0000 | Fail |
| `3_PROSTATE` (2,000) | 3.80% | 3.80% | $-9.42$ | Pass | **+0.1558** | Pass |
| `4_GBM` (2,000) | 0.00% | 0.05% | $-5.01$ | Pass | 0.0000 | Safety-only |
| `1B_HNSCC_Hybrid` (5,000) | 21.12% | 7.90% | $-12.23$ | Expl. | $-0.0895$ | Expl. |
| `2B_NSCLC_Huang_CRT` (4,000) | 52.42% | 42.76% | 0.00 (Veto) | Expl. | 0.0000 | Expl. |

### 3.4 Global Sensitivity, LQL Guardrails, and Contour-Availability Audits
Across the 4 primary sites (8 tumour + 2 shared OAR parameters; approximate row-bootstrap $S_{Ti}$, Figure 5A), intrinsic radiosensitivity ($\alpha_s$) and clonogen density ($\rho_{\mathrm{clon}}$) dominated $\Delta P^+_{\mathrm{indep}}$ variance, with OAR $TD_{50}$ driving NSCLC sensitivity. Randomized-direction Morris screening (`pos_step_frac = 0.556`) confirmed consistent $\mu^*$ influence rankings. LKB-scoped high-dose LQL divergence remained $\le 0.0225$ ($\le 8\text{ Gy/fx}$) and $\le 0.0529$ ($> 8\text{ Gy/fx}$) with zero feasibility flips (Figure 5B; `N/A` for logistic OARs). In the overlapping OpenKBP $N = 167$ 3-OAR contour-availability sensitivity cohort (which includes the $N = 78$ pool and is **not** external validation, Figure 5C), `best_h1a` achieved $80.8\%$ 3-OAR feasibility and mean $P^+_{\mathrm{indep}} = 0.7743$ vs `S_std` ($76.6\%$, $0.4208$). Adaptive composite toxicity remained bounded across $\rho_{\mathrm{event}} \in \{0.0, 0.25, 0.50\}$ (Figure 5D).

---

## 4. Discussion

This preregistered *in silico* study shows that non-uniform temporal fractionation and weekly biologically adaptive radiotherapy do not produce universal gains; instead, their value is sharply governed by tumour $\alpha/\beta$, repopulation lag $T_k$, and the steepness of OAR dose–volume constraints. In HNSCC (`1A`) and localized prostate (`3_PROSTATE`), overcoming repopulation or exploiting low $\alpha/\beta$ yielded substantial open-loop and adaptive gains within safety limits. Conversely, in NSCLC (`2A`, `2B`), acute oesophageal toxicity forced protective de-escalation, causing the global 3-site efficacy family to fail.

Several methodological limitations must be emphasized. First, all results are purely computational and hypothesis-generating; `P+_indep` is an independence-based composite score rather than a validated joint clinical outcome, and OAR endpoints span heterogeneous follow-up horizons. Second, HNSCC virtual patients resample from $N = 31$ standard-feasible OpenKBP plans, dysphagia uses synthetic archetypes, and `2A_NSCLC_Belderbos_RT` extrapolates a non-concurrent LKB oesophageal model onto a concurrent-CRT tumour context. Third, Phase 4B pairs an *in vitro*-calibrated tumour posterior (`808 USC / 192 LQ`, with wide cluster-bootstrap CIs) with provisional site-specific priors and study-defined $\tau_O$ limits. Fourth, Set B represents independent MCMC draws from the same fitted posterior rather than external clinical validation, and $N = 167$ represents overlapping 3-OAR contour-availability sensitivity rather than an independent cohort.

---

## 5. Conclusion

Within this preregistered computational framework, model-derived non-uniform schedules and weekly biologically adaptive delivery improve composite therapeutic scores in HNSCC and prostate cancer while respecting strict OAR limits, whereas thoracic oesophageal constraints in NSCLC necessitate protective de-escalation and prevent global multi-site efficacy confirmation.

---

## Figure Legends

- **Figure 1.** Conceptual framework mapping uniform 2.0 Gy/fx radiotherapy to model-derived non-uniform archetypes and weekly adaptive delivery across the modelled radiobiological and normal-tissue mechanisms (explicitly excluding cell-cycle redistribution and immune reactivation).
- **Figure 2.** Day-by-day model-derived candidate schedule gallery (`S_std`, `best_h1a`, `h1b_champion`) across all six non-pooled clinical configurations, annotated with fraction count, total dose, OTT, and role-matched Set B $E[\Delta P^+_{\mathrm{indep}}]$.
- **Figure 3.** Clonogen surviving-fraction kinetics relative to repopulation lag $T_k$ (left) and exact per-bin DVH-averaged LKB $\mathrm{EQD2}$ across critical OARs (right) for the four primary configurations.
- **Figure 4.** Open-loop Set B portfolio-union $P(\mathrm{H1a})$ and role-matched $E[\Delta P^+_{\mathrm{indep}}]$ (A), weekly adaptive composite toxicity vs $10\%$ cap (B), median paired $\Delta P^+_{\mathrm{indep}}$ (C), and weekly adaptation cadence distribution (D).
- **Figure 5.** Four-site joint global sensitivity heatmap (A), LKB-scoped high-dose LQL divergence (B), overlapping OpenKBP $N = 167$ 3-OAR contour-availability sensitivity (C), and inter-organ event correlation sensitivity $\rho_{\mathrm{event}} \in \{0.0, 0.25, 0.50\}$ (D).

---

## References

1. Thames HD, Hendry JH. *Fractionation in Radiotherapy*. London: Taylor & Francis; 1987.
2. Withers HR. Biologic basis for altered fractionation schemes. *Cancer*. 1985;55(9 Suppl):2086–2095.
3. Tao Y, Auperin A, Blanchard P, et al. Concurrent cisplatin and dose escalation with intensity-modulated radiotherapy (IMRT) versus conventional radiotherapy for locally advanced head and neck squamous cell carcinomas (HNSCC): GORTEC 2004-01 randomized phase III trial. *Radiother Oncol*. 2020;150:18–25. doi:10.1016/j.radonc.2020.05.021.
4. Beitler JJ, Zhang Q, Fu KK, et al. Final results of local-regional control and late toxicity of RTOG 9003: a randomized trial of altered fractionation radiation for locally advanced head and neck cancer. *Int J Radiat Oncol Biol Phys*. 2014;89(1):13–20.
5. Dearnaley D, Syndikus I, Mossop H, et al. Conventional versus hypofractionated high-dose intensity-modulated radiotherapy for prostate cancer: 5-year outcomes of the randomised, non-inferiority, phase 3 CHHiP trial. *Lancet Oncol*. 2016;17(8):1047–1060.
6. Fowler JF. 21 years of biologically effective dose. *Br J Radiol*. 2010;83(991):554–568.
7. Marks LB, Yorke ED, Jackson A, et al. Use of normal tissue complication probability models in the clinic. *Int J Radiat Oncol Biol Phys*. 2010;76(3 Suppl):S10–S19.
8. Fu A, Ungun B, Xing L, Boyd S. A convex optimization approach to radiation therapy fractionation. *SIAM J Optim*. 2019;29(2):1495–1518.
9. Saberian F, Ghate A, Kim M. Optimal fractionation in radiotherapy with multiple normal tissues. *Math Med Biol*. 2016;33(2):211–252.
10. Boustani J, Grapin M, Laurent PA, Apetoh L, Mirjolet C. The 6th R of radiobiology: reactivation of anti-tumor immune response. *Cancers*. 2019;11(6):860.
11. Babier A, Zhang B, Mahmood R, et al. OpenKBP: The open-access knowledge-based planning grand challenge and dataset. *Med Phys*. 2021;48(9):5549–5561.
12. Burman C, Kutcher GJ, Emami B, Goitein M. Fitting of normal tissue tolerance data to an analytic function. *Int J Radiat Oncol Biol Phys*. 1991;21(1):123–135.
13. Christianen ME, Schilstra C, Beetz I, et al. Predictive modelling for swallowing dysfunction after primary (chemo)radiation: results of a prospective observational study. *Radiother Oncol*. 2012;105(1):107–114.
14. Kim YH, Ahn SJ, Moon SH, et al. Phase II study of dose-escalated intensity-modulated radiotherapy with concurrent chemotherapy in stage III non-small cell lung cancer (KROG 09-03). *Int J Radiat Oncol Biol Phys*. 2023;115(4):873–885. doi:10.1016/j.ijrobp.2022.10.014.
15. Belderbos J, Heemsbergen W, Hoogeman M, Pengel K, Rossi M, Lebesque J. Acute esophageal toxicity in non-small cell lung cancer patients after high dose conformal radiotherapy. *Radiother Oncol*. 2005;75(2):157–164.
16. Huang EX, Bradley JD, El Naqa I, et al. Modeling the risk of radiation-induced acute esophagitis for combined Washington University and RTOG trial 93-11 lung cancer patients. *Int J Radiat Oncol Biol Phys*. 2012;82(5):1674–1679.
17. Vogelius IR, Bentzen SM. Diminishing returns from dose escalation in prostate cancer: a systematic review and meta-analysis of $\alpha/\beta$ ratio. *Int J Radiat Oncol Biol Phys*. 2018;100(4):899–908.
