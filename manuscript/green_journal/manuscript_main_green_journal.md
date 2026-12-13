# Revisiting a Century of Uniform Daily Fractionation: Temporally Modulated and Biologically Adaptive Radiotherapy Schedules Across Four Solid Tumours

## Abstract

**Purpose:** External-beam radiotherapy has defaulted for a century to uniform 2.0 Gy weekday fractions despite time-varying repopulation, hypoxia, and normal-tissue repair. We evaluated when temporally modulated and weekly adaptive schedules outperform standard regimens *in silico* across four solid tumours under organ-at-risk (OAR) caps and radiobiological uncertainty.

**Methods:** Using a preregistered radiobiological engine calibrated to 2,853 direct clonogen survival measurements (Universal Survival Curve 79.7%, Linear-Quadratic 20.3%; cluster stacking), we optimized fraction dose and timing across six scenarios: head and neck squamous cell carcinoma (HNSCC; 31 matched OpenKBP plans, plus dysphagia), non-small cell lung cancer (NSCLC; RT-alone and concurrent chemoradiotherapy), localized prostate, and glioblastoma. Open-loop schedules were audited via an independence-based composite index ($P^+_{\text{indep}}$), and weekly adaptive radiotherapy was tested in paired virtual cohorts ($V \ge 2,000$) under a 10% composite toxicity cap.

**Results:** OAR-non-worsening modulated schedules improved posterior $P^+_{\text{indep}}$ in HNSCC (99.9% standard OARs, 98.8% dysphagia; +0.335 and +0.229) via accelerated twice-daily (66.75 Gy/38 fx, 30.4 d) or moderately hypofractionated weekday regimens (62.50 Gy/25 fx), but not in prostate (68.6%), NSCLC (21.0% RT-alone; 13.3% CRT), or glioblastoma (0.7%). In weekly adaptive simulations, composite toxicity stayed within 10% in prostate (3.8%), glioblastoma (0.05%), and HNSCC (9.7% vs 14.0%; $\Delta P^+_{\text{indep}} = +0.218$), while prostate gained $+0.174$. NSCLC RT-alone exceeded 10% (12.8% vs 15.5%), preventing global multi-site confirmation.

**Conclusions:** In this hypothesis-generating *in silico* study, departing from uniform 2.0 Gy/fx yields site-specific gains—most robustly in HNSCC and prostate cancer—while thoracic esophagitis and baseline OAR tolerances bound adaptive escalation.

**Keywords:** Radiotherapy fractionation; Biologically effective dose; Normal tissue complication probability; Accelerated repopulation; Adaptive radiotherapy; In silico clinical trial

---

## 1. Introduction

For nearly a century, curative external-beam radiotherapy has relied on a remarkably uniform temporal template: 1.8–2.0 Gy delivered once daily, Monday through Friday, over 5 to 8 weeks. This convention rests on classical assumptions of stationary tumour radiosensitivity and complete inter-fraction normal-tissue repair. Yet clinical and experimental radiobiology—codified across the "Rs" of radiobiology (sublethal damage repair, accelerated clonogen repopulation after a lag $T_k$, reoxygenation of hypoxic compartments, intrinsic radiosensitivity $\alpha/\beta$, cell-cycle redistribution, microenvironmental reactivation, and normal-tissue tolerance)—demonstrates that neither the tumour nor the surrounding organs at risk (OARs) remain static during treatment [1,3,10].

When a schedule ignores these time-dependent dynamics, two clinical inefficiencies arise. First, in rapidly proliferating tumours such as head and neck squamous cell carcinoma (HNSCC), non-small cell lung cancer (NSCLC), and glioblastoma (GBM), extending overall treatment time (OTT) beyond $T_k$ forces late fractions to fight accelerated repopulation [3,9]. Second, delivering fixed 2.0 Gy fractions throughout treatment cannot exploit early-vs-late shifts in tumour hypoxia or differential repair half-lives ($T_{1/2}$) between tumour and late-responding OARs [1,10]. Recent mathematical scheduling studies have shown that variable fraction sizes and non-uniform inter-fraction intervals can increase tumour cell kill at fixed biologically effective dose (BED) [1], but clinical translation requires answering three practical questions for radiation oncologists:

1. **What do optimal non-uniform schedules actually look like day-by-day?** Are they clinically deliverable regimens with coherent radiobiological logic, or fragile numerical artefacts?
2. **Do open-loop modulated schedules remain superior when radiobiological uncertainty is propagated?** Specifically, do they outperform standard uniform regimens without worsening any individual OAR's normal-tissue complication probability (NTCP)?
3. **Can weekly biologically adaptive dose and cadence adjustments safely outperform fixed schedules** when tumour volume and hypoxia measurements are noisy and subject to strict composite toxicity caps?

To address these questions transparently, we executed a preregistered, hypothesis-generating *in silico* investigation (`https://osf.io/b7nwa/overview?view_only=e0613d52f00c48328bf0b72456953c42`) across four solid tumours and six non-pooled clinical configurations (**Figure 1**, **Table 1**). We deliberately report both site-specific therapeutic gains and the negative, safety-vetoed boundaries where thoracic and dysphagia tolerances limit escalation.

---

## 2. Materials and Methods

### 2.1 Study Design, Preregistration, and Non-Clinical Scope

This study is a pure computational *in silico* modelling investigation; no prospective patient data, clinical trial interventions, or institutional review board records were used. All primary endpoints, OAR tolerance caps ($\tau_O$), and statistical decision rules were preregistered prior to data analysis, with two post-registration addenda (`OSF_Deviation_001` and `OSF_Deviation_002`, detailed in **Supplementary Table S1**) timestamped on OSF to preserve complete-contour OpenKBP matching without imputation. Because multi-organ clinical outcome data are unavailable across all endpoints simultaneously, our primary composite therapeutic index, $P^+_{\text{indep}} = \text{TCP}_{\text{EoT}} \prod_O (1 - \text{NTCP}_O)$, is explicitly defined as an independence-based composite index rather than a clinically validated joint probability of uncomplicated control; we pair it throughout with Fréchet bounds and explicit inter-organ event-correlation sensitivity.

### 2.2 Six Clinical Scenarios and Dosimetric Cohorts

We evaluated six non-pooled clinical scenarios (**Table 1**):
1. **HNSCC Standard OARs** (`70.0 Gy / 35 fx` baseline, $\alpha/\beta = 10$ Gy, $T_k = 28$ d): Evaluated on OpenKBP intensity-modulated plans (`CC-BY-4.0`) [2]. Among 200 training cases, 78 had complete contours across brainstem, spinal cord, parotids, and larynx (`OSF_Deviation_001`), and 31 met all baseline $\tau_O$ caps (`OSF_Deviation_002`). External geometry robustness was tested separately on 167 unseen 3-OAR OpenKBP plans.
2. **HNSCC with Dysphagia Constraints** (`70.0 Gy / 35 fx` baseline): Combines the matched 31-plan HNSCC cohort with superior pharyngeal constrictor muscle (SPCM) and supraglottic larynx (SGL) logistic dysphagia tolerances from Christianen et al. ($\tau = 0.35$) [4].
3. **Stage III NSCLC RT-Alone** (`60.0 Gy / 30 fx` baseline, $\alpha/\beta = 10$ Gy, $T_k = 21$ d): Evaluated on parametric Moderate-Sparing dose-volume histograms (DVHs) using Belderbos et al. non-concurrent esophageal Lyman-Kutcher-Burman (LKB) tolerance ($\tau = 0.30$) [5], lung pneumonitis [14], spinal cord, and pericardium constraints [10].
4. **Stage III NSCLC Concurrent Chemoradiotherapy (CRT)** (`60.0 Gy / 30 fx` baseline): Explores Huang et al. physical mean-dose logistic acute esophagitis under concurrent chemotherapy ($\tau = 0.55$) [7], kept strictly separate from RT-alone.
5. **Localized Prostate Cancer** (`78.0 Gy / 39 fx` baseline, $\alpha/\beta = 1.8$ Gy, $T_k = 42$ d) [8]: Rectum [12], bladder, and femoral head LKB constraints [10], with no serial central nervous system (CNS) OARs.
6. **Post-Resection Glioblastoma** (`60.0 Gy / 30 fx` baseline, $\alpha/\beta = 8.0$ Gy, $T_k = 14$ d) [9]: Brainstem, optic pathway, and normal brain LKB constraints [10], designated *a priori* as a safety-only cohort because $\text{TCP}_{\text{EoT}}$ remains near zero across standard schedules.

### 2.3 Mechanistic 7-R Radiobiology and Multi-Model Calibration

Tumour clonogen kinetics were simulated using a hybrid impulse–ordinary differential equation (ODE) model incorporating sensitive ($N_s$), resistant ($N_r$), hypoxic ($N_h$), and doomed ($N_d$) compartments, continuous sublethal damage repair ($T_{1/2,T} = 1.0$ h), oxygen enhancement ratio (OER), reoxygenation, and logistic accelerated repopulation initiating at $T_k$ (**Figure 1**, **Supplementary Section S1**). Normal-tissue responses used continuous-time Markov Lea–Catcheside repair ($G_{\text{eff}}$) mapped into EQD2 and LKB NTCP [10–14] for 14 LKB endpoints, and physical/raw-dose logistic models for dysphagia [4] and CRT esophagitis [7]. All 16 outer NTCP uncertainty specifications (`6` published 95% confidence intervals, `1` published 68% interval, and `9` provisional coefficient-of-variation assumptions: `6 PUBLISHED_95CI + 1 PUBLISHED_SD_1D_68PCT_INTERVAL + 9 PROVISIONAL_CV_ASSUMPTION = 16`) carry explicit `PRESPECIFIED_SENSITIVITY_NOT_FITTED_POSTERIOR` and `PROVISIONAL_PATIENT_HETEROGENEITY_ASSUMPTION` tags (**Supplementary Table S2**).

To quantify tumour radiosensitivity uncertainty without fabricating clinical outcomes, we calibrated four survival models—Linear-Quadratic (LQ), Linear-Quadratic-Linear (LQL), Universal Survival Curve (USC), and Induced Repair (IndRep)—against 2,853 direct *in vitro* clonogen survival measurements (excluding 280 derived $\alpha/\beta$ summaries) using an experiment-clustered hierarchical Bayesian likelihood and Yao Bayesian stacking (**Supplementary Section S2**, **Supplementary Figure S3**). Cluster-grouped cross-validation selected USC (79.7%) and LQ (20.3%), with zero Hamiltonian Monte Carlo divergences and all rank-normalized $\hat{R} \le 1.003$ and bulk/tail effective sample sizes $\ge 1,618$. Posterior $\alpha$ shifts were transported to clinical sites via a heuristic bridge while preserving site-specific $\alpha/\beta$, $T_k$, and clonogen density priors (**Supplementary Section S2**).

### 2.4 Schedule Optimization, Open-Loop Confirmation, and Adaptive Simulation

Candidate schedules were explored across two dose domains—primary ($\le 8.0$ Gy/fraction) and exploratory ($> 8.0$ Gy/fraction)—using exhaustive template enumeration followed by multi-objective evolutionary search and quality-diversity illumination (**Supplementary Section S3**, **Supplementary Figure S1**). We also verified a convex OAR-BED quadratic programming benchmark at fixed fraction number and total dose (**Supplementary Table S3**) and separated dynamic iso-effect comparisons into iso-TCP and iso-survivor-burden regimes (**Supplementary Figure S2**).

From the primary ($\le 8.0$ Gy/fx) frontier, two distinct clinical roles were locked *a priori* per scenario:
- **Strictly OAR-Sparing (`best_h1a`):** The highest-index candidate whose matched OAR NTCPs and OTT do not exceed standard uniform RT ($\text{NTCP}_O \le \text{NTCP}_O(S_{\text{std}})$ for all OARs).
- **Maximum-Control Cap-Feasible (`h1b_champion`):** The highest-index candidate within regulatory $\tau_O$ caps, permitted to trade controlled OAR margin for higher tumour BED.

Independent posterior confirmation (`N_B = 1,000–3,000` draws) tested whether modulated schedules dominated standard RT under strict non-worsening (`H1b`) or portfolio-union `H1a` criteria ($\ge 95\%$ posterior dominance, Monte Carlo standard error $\le 0.010$).

Finally, weekly biologically adaptive radiotherapy was evaluated in paired virtual cohorts ($V = 2,000–2,143$ patients, sized from discarded blinded pilots of $V = 300$; **Supplementary Section S4**). At each weekly decision point, a 2,000-particle Liu–West filter assimilated noisy tumour volume and hypoxia measurements (Student-$t_4$ errors with 10% missingness) and selected among 12 causal temporal-plus-dose actions—continuing standard cadence, accelerating (twice-daily compression), inserting recovery breaks, or switching to fewer fractions—subject to hard per-OAR and composite safety guards. Safety required passing a four-component intersection-union test (IUT: composite non-inferiority $\Delta_{\text{NI}} = +0.02$, composite cap $\le 10\%$, serial CNS non-inferiority $+0.010$, and serial cap $\le 1.5\%$) under Holm step-down ($\alpha = 0.025$), paired with Wilcoxon efficacy testing ($\alpha = 0.05$). Error control is explicitly qualified as: `Asymptotic FWER <= 2.5% for C1/C3 (MaxSafe Tango / unstratified Tango 1998); finite-sample Hoeffding-conservative for C2/C4`.

---

## 3. Results

### 3.1 Day-by-Day Clinical Archetypes of Optimal Modulated Schedules

Departing from uniform 2.0 Gy weekday delivery produced four distinct, radiobiologically coherent schedule archetypes (**Figure 2**, **Table 2**):

1. **Accelerated Gently Escalating Twice-Daily (BID) Schedules (HNSCC Standard OARs, NSCLC RT-Alone, GBM):** In HNSCC (`1A`), the strictly OAR-sparing schedule delivered `66.75 Gy` in `38` fractions over `30.4 days` (`0.50–3.00 Gy/fx`, `25` BID pairs, gently escalating from `1.59 Gy` early to `1.92 Gy` late). Although nominal complete-repair LQ BED was slightly lower than standard `70.0 Gy / 35 fx` (`79.77` vs `84.00 Gy`), compressing OTT from `47.0` to `30.4` days avoided 17 days of accelerated repopulation beyond $T_k = 28$ days, raising time-adjusted tumour BED from `72.12` to `78.85 Gy` while **reducing** matched maximum OAR NTCP (`6.96%` vs `7.71%`). Pushing to the maximum-control `h1b_champion` (`71.25 Gy / 45 fx`, `33.0 d`, `35` BID pairs) raised time-adjusted BED to `81.89 Gy` and $\text{TCP}_{\text{EoT}}$ from `0.50` to `0.95` at `7.78%` max OAR NTCP. Similar accelerated BID compression appeared in NSCLC RT-alone (`58.00 Gy / 42 fx`, `25.9 d`, max OAR `7.27%` vs `8.18%`) and GBM (`55.00 Gy / 29 fx`, `21.9 d`).
2. **Moderately Hypofractionated Weekday-Only Schedules (HNSCC with Dysphagia):** Adding swallowing constraints (`SPCM/SGL`) penalized high fraction counts via cumulative mean pharyngeal dose. Optimization shifted away from BID hyperfractionation toward weekday-only moderate hypofractionation: `62.50 Gy / 25 fx` over `33.0 days` (`1.50–3.00 Gy/fx`, OAR-sparing `7.23%` vs `10.08%`) and `60.00 Gy / 20 fx` over `26.0 days` (`2.00–4.00 Gy/fx`, `7.44%`).
3. **Spaced Escalating 7-Fraction Hypofractionation (Localized Prostate):** Exploiting prostate's low $\alpha/\beta = 1.8$ Gy and slow repopulation ($T_k = 42$ d), both prostate optima collapsed from `78.0 Gy / 39 fx` (`53.0 d`) to `7` fractions spaced over `32.8–35.7 days` with 5–6 multi-day intervals ($\ge 48$ h) and late dose escalation up to `8.0 Gy/fx`. The OAR-sparing `38.50 Gy / 7 fx` regimen achieved `195.79 Gy` time-adjusted BED (vs `162.36 Gy` standard) at lower rectal NTCP (`1.55%` vs `1.64%`), while `47.25 Gy / 7 fx` reached `232.84 Gy` BED and `0.86` $\text{TCP}_{\text{EoT}}$ at `14.11%` rectal NTCP (**Figure 3**).

### 3.2 Clonogen Surviving Fraction Kinetics and Matched OAR Tolerance

**Figure 3** illustrates the underlying radiobiological mechanism across all four primary sites. Under standard uniform `2.0 Gy/fx`, clonogen surviving fraction plateaus or slows after $T_k$ (`14–28 d` in HNSCC, NSCLC, and GBM), whereas accelerated BID regimens drive log-survival steeply downward before repopulation accelerates. Simultaneously, exploiting differential repair half-lives ($T_{1/2}$) and lower total physical doses keeps matched parotid, larynx, spinal cord, and rectal NTCPs below both baseline and $\tau_O$ caps for the OAR-sparing candidates (**Figure 3**, right column).

### 3.3 Open-Loop Posterior Confirmation: HNSCC Dominance vs Thoracic/GBM Limits

Under multi-model posterior uncertainty, no single fixed champion passed the strictest `H1b` non-worsening gate across all draws (`0.000` everywhere; **Table 2**, **Figure 4A**). Under the portfolio-union `H1a` criterion, modulated schedules achieved $>95\%$ posterior dominance in **both HNSCC configurations**: `99.9%` (`0.999167`, MCSE `0.0006`, $E[\Delta P^+_{\text{indep}}] = +0.335$) for standard OARs and `98.8%` (`0.988333`, MCSE `0.0022`, $+0.229$) with dysphagia. By contrast, `H1a` dominance was **not** confirmed in localized prostate (`68.6%`, $+0.530$), NSCLC RT-alone (`21.0%`, $+0.446$), NSCLC concurrent CRT (`13.3%` High/Moderate, `0.0%` Low), or glioblastoma (`0.7%`, $+0.102$), reflecting sensitivity to OAR tolerance uncertainty when schedules operate near $\tau_O$.

### 3.4 Weekly Biologically Adaptive Radiotherapy: Site-Specific Gains and Safety Vetoes

In paired virtual-patient simulations (**Table 3**, **Figure 4B–D**), weekly adaptive RT reduced or maintained composite toxicity relative to standard uniform delivery across all six cohorts, but **three of six** cohorts still exceeded the hard `10%` composite toxicity cap under correlated multi-organ event sampling ($\rho_{\text{event}} = 0.25$):
- **Confirmed Safety & Efficacy Sites:** In **HNSCC (`1A`)**, weekly adaptation reduced composite toxicity from `14.0%` to `9.7%` (`log10(p_IUT) = -3.14`), raising median $P^+_{\text{indep}}$ by `+0.218` (`log10(p_W) = -308.09`) using a balanced mix of standard (`46.7%`), accelerated (`46.7%`), and break/hypofractionated (`6.5%`) decisions. In **localized prostate (`3`)**, adaptive delivery maintained `3.8%` composite toxicity (`log10(p_IUT) = -9.42`) while delivering `+0.174` median $\Delta P^+_{\text{indep}}$ (`log10(p_W) = -317.20`) with zero safety fallbacks. **Glioblastoma (`4`)** passed its safety-only endpoint (`0.05%` vs `0.00%`, `log10(p_IUT) = -5.01`).
- **Safety-Vetoed Sites:** In **NSCLC RT-alone (`2A`)**, adaptive RT lowered composite toxicity from `15.5%` to `12.8%` (with `33.3%` safety fallbacks), yet `12.8% > 10%` triggered the prespecified safety veto (`log10(p_IUT) = 0.0`). Consequently, neither the 4-site primary safety family nor the 3-site efficacy family passed globally. Exploratory **HNSCC + Dysphagia (`1B`)** (`16.9%` vs `22.3%`, `+0.130` $\Delta P^+_{\text{indep}}$) and **NSCLC CRT (`2B`)** (`48.5%` vs `52.7%`, `100%` fallbacks) were likewise vetoed above `10%`. Outer parameter robustness (`R = 50`, `SECONDARY_SENSITIVITY_CANNOT_ALTER_PRIMARY_DECISION`) passed in `92%` of prostate, `68%` of GBM, `50%` of HNSCC, and `12%` of NSCLC RT-alone replicates.

### 3.5 Which "R" Governs Each Tumour? Sensitivity, High-Dose Guardrails, and External Validation

Joint 10-parameter Sobol decomposition (**Figure 5A**, **Supplementary Table S4**) revealed site-specific radiobiological drivers: intrinsic radiosensitivity ($\alpha_s$, $S_{Ti} = 0.96$–$1.00$), clonogen density ($\rho_{\text{clon}}$, $0.59$–$0.82$), and repopulation kick-off ($T_k$, $0.28$) dominated HNSCC, NSCLC, and GBM, whereas fraction-size sensitivity ($\beta_s$, $S_{Ti} = 0.79$) and $\rho_{\text{clon}}$ ($0.38$) governed prostate cancer. Randomized-direction Morris screening (`pos_step_frac = 0.556` across all sites) confirmed these rankings.

High-dose LQL vs LQ auditing (**Figure 5B**) demonstrated that Guerrero–Li LQL adjustments apply strictly to LKB OARs (`scope_qualification: LKB_OAR_MODELS_ONLY_LOGISTIC_ENDPOINTS_UNCHANGED_BY_LQL`), reaching `11.8%` (`<= 8 Gy/fx`) to `12.6%` (`> 8 Gy/fx`) maximum $|\Delta \text{NTCP}|$ in prostate rectum while leaving physical-dose logistic endpoints (dysphagia, CRT esophagitis) invariant (`null`). Therapeutic window auditing (`W_95/5`) was attainable across five configurations (`0.57–0.95`) but `UNATTAINABLE_BASELINE_GT_5PCT` in NSCLC CRT (`16.38%` zero-dose baseline esophagitis).

On **167 unseen 3-OAR OpenKBP HNSCC plans** (`EXPLORATORY_3OAR_GEOMETRY_SENSITIVITY_NEVER_POOLED_WITH_N31_PRIMARY`, **Figure 5C**), the OAR-sparing modulated schedule (`66.75 Gy / 38 fx`) achieved `80.8%` cap feasibility and `0.77` mean $P^+_{\text{indep}}$, outperforming standard `70 Gy / 35 fx` (`76.7%` feasibility, `0.42` mean $P^+_{\text{indep}}$). Across inter-organ event correlations $\rho_{\text{event}} \in \{0.0, 0.25, 0.50\}$ (**Figure 5D**), adaptive composite toxicity remained stable (`9.2%–9.7%` HNSCC; `3.8%` prostate; `11.5%–13.2%` NSCLC RT-alone) and bounded by exact Fréchet intervals (**Table 3**, **Supplementary Table S5**).

---

## 4. Discussion

### 4.1 Clinical Meaning of the Discovered Schedules

Our findings translate abstract mathematical fractionation optimization into four clinically recognizable strategies grounded in the 7 Rs of radiobiology (**Figure 1**, **Figure 2**). First, in rapidly repopulating HNSCC ($T_k \approx 28$ d), accelerated gently escalating BID regimens (`66.75 Gy / 38 fx` over `30.4 d`) compress overall treatment time by 16–17 days, reclaiming ~`6.7 Gy` of time-adjusted tumour BED without exceeding baseline parotid, larynx, or spinal cord NTCPs (**Figure 3**). This mechanism aligns with clinical hyperfractionation and accelerated radiotherapy evidence [3] while adding gentle late dose escalation to counter residual hypoxic clones. Second, when pharyngeal constrictor and supraglottic dysphagia constraints are active, the optimal geometry shifts away from high-fraction-count BID toward `20–25` weekday fractions (`60.0–62.5 Gy`), demonstrating how a single additional OAR constraint restructures the optimal temporal archetype. Third, in localized prostate cancer ($\alpha/\beta = 1.8$ Gy), spacing 7 fractions across 5 weeks (`38.50–47.25 Gy`) maximizes late-responding tumour BED while permitting full normal-tissue recovery between fractions, consistent with ultra-hypofractionation radiobiology [8,12].

### 4.2 Why Weekly Adaptive RT Succeeded in HNSCC and Prostate but Was Vetoed in NSCLC

Presenting negative and safety-vetoed results alongside positive findings is essential for clinical credibility. In our paired virtual-patient simulations, weekly adaptation achieved substantial composite index gains in HNSCC (`+0.218`) and prostate (`+0.174`), where baseline standard toxicity was either manageable (`3.8%` prostate) or reducible below `10%` via cadence and dose modulation (`14.0%` to `9.7%` in HNSCC). In Stage III NSCLC RT-alone, however, baseline composite toxicity under `60 Gy / 30 fx` was already `15.5%` under correlated multi-organ event sampling; although weekly adaptation lowered toxicity to `12.8%`, it remained above the strict `10%` cap. Similarly, NSCLC concurrent CRT carried a `16.38%` zero-dose baseline esophagitis risk in Huang et al.'s logistic model [7], rendering `W_95/5` unattainable and forcing 100% safety fallbacks. These results highlight a key clinical lesson: **temporal modulation and weekly adaptation cannot rescue schedules whose baseline spatial OAR dosimetry already breaches population toxicity caps.**

### 4.3 Methodological Limitations and Transport Boundaries

Several strict limitations govern interpretation (**Supplementary Table S6**):
1. **Hypothesis-Generating *In Silico* Scope:** All outcomes are simulated; no prospective patient outcomes or clinical trial data were collected.
2. **Model-Transport Boundaries:** NSCLC RT-alone (`2A`) transports Belderbos et al.'s non-concurrent esophageal LKB model (`n = 119` non-concurrent patients) alongside RTOG/KROG-style lung/cord priors (`model_conditional_cross_cohort_extrapolation`) [5,6,14]. NSCLC CRT (`2B`) uses Huang et al.'s physical mean-dose logistic model, which is invariant to fraction-size LQ/LQL changes [7]. HNSCC dysphagia (`1B`) extrapolates Christianen et al. logistic constraints onto OpenKBP plans lacking segmented SPCM/SGL contours [4].
3. **In Vitro Survival Calibration & Composite Index:** Survival curves were calibrated to 2,853 *in vitro* direct-SF measurements (`USC 79.7% / LQ 20.3%`) and mapped to clinical sites via a heuristic $\alpha$ bridge. Furthermore, $P^+_{\text{indep}}$ assumes statistical independence across OARs; true joint clinical uncomplicated control requires empirical patient-level toxicity correlation data, bounded here via Fréchet intervals and $\rho_{\text{event}}$ sweeps.
4. **High-Dose LQL Guardrail:** Prostate's `11.8%–12.6%` LQL vs LQ divergence above `7–8 Gy/fx` underscores that standard LQ extrapolation should not be used uncritically at extreme stereotactic doses without LQL sensitivity checks.

### 4.4 Conclusion

Revisiting a century of uniform 2.0 Gy daily radiotherapy reveals that temporally modulated schedules—specifically accelerated escalating BID in HNSCC, moderate 20–25 fx hypofractionation under dysphagia constraints, and spaced escalating 7-fx regimens in prostate cancer—can improve model-based tumour control at matched or lower OAR NTCP *in silico*. Weekly biologically adaptive modulation further improves HNSCC and prostate therapeutic indices within a 10% safety cap, whereas thoracic esophagitis tolerances bound NSCLC escalation. These hypothesis-generating schedules motivate prospective *in silico* treatment-planning and early-phase clinical feasibility studies.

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

### Table 1. Clinical Scenarios, Baseline Uniform Prescriptions, Radiobiological Parameters, and OAR Tolerances

| Clinical Scenario | Baseline Uniform Regimen | Tumour $\alpha/\beta$ (Gy) & $T_k$ (d) | Dosimetric Cohort | Adaptive Role | Critical OARs & Tolerance Caps ($\tau_O$) |
| --- | --- | --- | --- | --- | --- |
| HNSCC (Standard OARs) | `70.0 Gy / 35 fx` (`2.0 Gy/fx`, 47 d) | 10.0 Gy; $T_k = 28$ d | OpenKBP $N=31$ matched (plus $N=167$ ext.) | Confirmatory | Cord `1%`, Brainstem `1%`, Parotid `25%`, Larynx `25%` |
| HNSCC (+Dysphagia) | `70.0 Gy / 35 fx` (`2.0 Gy/fx`, 47 d) | 10.0 Gy; $T_k = 28$ d | OpenKBP $N=31$ + Christianen SPCM/SGL | Exploratory | Standard OARs + Swallowing SPCM/SGL `35%` |
| NSCLC (RT-Alone) | `60.0 Gy / 30 fx` (`2.0 Gy/fx`, 40 d) | 10.0 Gy; $T_k = 21$ d | Moderate-Sparing Tier B DVHs | Confirmatory | Lungs `20%`, Esophagus (LKB) `30%`, Cord `1%`, Pericardium `5%` |
| NSCLC (Concurrent CRT) | `60.0 Gy / 30 fx` (`2.0 Gy/fx`, 40 d) | 10.0 Gy; $T_k = 21$ d | High/Mod/Low Tier B DVHs | Exploratory | Lungs `20%`, Esophagus (CRT) `55%`, Cord `1%`, Pericardium `5%` |
| Localized Prostate | `78.0 Gy / 39 fx` (`2.0 Gy/fx`, 53 d) | 1.8 Gy; $T_k = 42$ d | Moderate-Sparing Tier B DVHs | Confirmatory | Rectum `15%`, Bladder `15%`, Femoral Heads `5%` |
| Glioblastoma | `60.0 Gy / 30 fx` (`2.0 Gy/fx`, 40 d) | 8.0 Gy; $T_k = 14$ d | Moderate-Sparing Tier B DVHs | Safety-only | Brainstem `1%`, Optic Pathway `1%`, Normal Brain `5%` |

### Table 2. Top Temporally Modulated Candidate Schedules vs. Standard Uniform Fractionation

| Clinical Scenario | Schedule Role | Regimen (`fx`, Total, Dose/fx, OTT) | Clinical Schedule Pattern | Time-Adj. BED (Gy) | Max OAR NTCP (%) | $\text{TCP}_{\text{EoT}}$ | $E[\Delta P^+_{\text{indep}}]$ | `H1a` Dominance |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| HNSCC (Std OARs) | Standard | `35 fx`, `70.0 Gy`, `2.0 Gy`, `47.0 d` | Standard weekday | 72.12 | 7.71% | 0.503 | — | — |
| HNSCC (Std OARs) | OAR-Sparing | `38 fx`, `66.75 Gy`, `0.50–3.00 Gy`, `30.4 d` | Accelerated gently escalating BID | 78.85 | 6.96% | 0.907 | +0.335 | **99.9%** (Pass) |
| HNSCC (Std OARs) | Max-Control | `45 fx`, `71.25 Gy`, `0.50–2.75 Gy`, `33.0 d` | Accelerated gently escalating BID | 81.89 | 7.78% | 0.950 | — | — |
| HNSCC (+Dysphagia) | OAR-Sparing | `25 fx`, `62.50 Gy`, `1.50–3.00 Gy`, `33.0 d` | Moderate hypofractionation (weekday) | 76.48 | 7.23% | 0.785 | +0.229 | **98.8%** (Pass) |
| HNSCC (+Dysphagia) | Max-Control | `20 fx`, `60.00 Gy`, `2.00–4.00 Gy`, `26.0 d` | Moderate hypofractionation (weekday) | 78.80 | 7.44% | 0.850 | — | — |
| NSCLC (RT-Alone) | Standard | `30 fx`, `60.0 Gy`, `2.0 Gy`, `40.0 d` | Standard weekday | 61.60 | 8.18% | 0.000 | — | — |
| NSCLC (RT-Alone) | OAR-Sparing | `42 fx`, `58.00 Gy`, `0.50–3.00 Gy`, `25.9 d` | Accelerated modulated BID | 65.51 | 7.27% | 0.000 | +0.446 | 21.0% (Fail) |
| NSCLC (RT-Alone) | Max-Control | `45 fx`, `75.50 Gy`, `0.50–3.50 Gy`, `26.4 d` | Accelerated gently escalating BID | 86.95 | 14.85% | 0.618 | — | — |
| NSCLC (CRT, Mod) | OAR-Sparing | `25 fx`, `52.75 Gy`, `0.50–3.25 Gy`, `14.5 d` | Accelerated gently escalating BID | 65.11 | 45.53% | 0.000 | +0.171 | 13.3% (Fail) |
| Localized Prostate | Standard | `39 fx`, `78.0 Gy`, `2.0 Gy`, `53.0 d` | Standard weekday | 162.36 | 1.64% | 0.000 | — | — |
| Localized Prostate | OAR-Sparing | `7 fx`, `38.50 Gy`, `0.50–8.00 Gy`, `35.7 d` | Spaced escalating 7-fx hypofrac. | 195.79 | 1.55% | 0.082 | +0.530 | 68.6% (Fail) |
| Localized Prostate | Max-Control | `7 fx`, `47.25 Gy`, `3.50–8.00 Gy`, `32.8 d` | Spaced escalating 7-fx hypofrac. | 232.84 | 14.11% | 0.860 | — | — |
| Glioblastoma | OAR-Sparing | `29 fx`, `55.00 Gy`, `0.50–3.50 Gy`, `21.9 d` | Accelerated gently escalating BID | 66.66 | 0.00% | 0.000 | +0.102 | 0.7% (Fail) |

### Table 3. Weekly Biologically Adaptive Radiotherapy Simulation Outcomes Across All Six Scenarios

| Clinical Scenario | $V_{\text{site}}$ | Comp. Tox. Std (%) | Comp. Tox. Adapt (%) | 10% Cap Verdict | Median $\Delta P^+_{\text{indep}}$ | Fréchet Bounds (%) | Primary Actions (Std / Accel / Break-Hypo) | $R=50$ Pass |
| --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: |
| HNSCC (Std OARs) | 2,024 | 14.03% | 9.73% | **Pass** ($\log_{10} p_{\text{IUT}}=-3.14$) | **+0.218** (Pass) | [7.51%, 10.47%] | 46.7% / 46.7% / 6.5% | 50% |
| NSCLC (RT-Alone) | 2,000 | 15.45% | 12.75% | **Vetoed** ($>10\%$, $\log_{10} p=0.0$) | 0.000 (Vetoed) | [8.70%, 13.70%] | 48.9% / 51.1% / 0.0% | 12% |
| Localized Prostate | 2,000 | 3.80% | 3.80% | **Pass** ($\log_{10} p_{\text{IUT}}=-9.42$) | **+0.174** (Pass) | [3.80%, 3.80%] | 50.6% / 30.8% / 18.6% | 92% |
| Glioblastoma | 2,000 | 0.00% | 0.05% | **Pass** ($\log_{10} p_{\text{IUT}}=-5.01$) | 0.000 (Safety-only) | [0.05%, 0.05%] | 0.0% / 100.0% / 0.0% | 68% |
| HNSCC (+Dysphagia) | 2,143 | 22.31% | 16.89% | Exploratory Veto ($>10\%$) | +0.130 | [7.05%, 18.90%] | 62.7% / 37.2% / 0.1% | 0% |
| NSCLC (Conc. CRT) | 2,000 | 52.70% | 48.50% | Exploratory Veto ($>10\%$) | 0.000 | [46.95%, 52.40%] | 100.0% / 0.0% / 0.0% | 0% |

---

## Figure Legends

- **Figure 1.** Conceptual framework mapping standard uniform 2.0 Gy/fx delivery against the four discovered temporally modulated archetypes (A) and the 7 Rs of radiobiology flowing into tumour BED, OAR EQD2, clonogen survival, and composite therapeutic index $P^+_{\text{indep}}$ (B).
- **Figure 2.** Day-by-day clinical treatment calendar gallery across all six clinical scenarios comparing standard uniform RT (grey) against the top strictly OAR-sparing (teal) and maximum-control cap-feasible (vermilion) schedules, annotated with fraction count, total dose, overall treatment time, and matched maximum OAR NTCP.
- **Figure 3.** Classic radiobiological comparison across four primary tumour sites (HNSCC, NSCLC RT-alone, localized prostate, glioblastoma): daily clonogen surviving fraction trajectories $\log_{10}(N_{\text{viable}}/N_0)$ with accelerated repopulation kick-off $T_k$ (left column) and matched critical OAR NTCP against clinical $\tau_O$ caps (right column).
- **Figure 4.** Open-loop vs. weekly biologically adaptive radiotherapy clinical outcomes across confirmatory and exploratory scenarios: (A) open-loop expected $\Delta P^+_{\text{indep}}$ and posterior dominance; (B) simulated weekly adaptive composite toxicity vs. 10% safety cap; (C) paired median $\Delta P^+_{\text{indep}}$; (D) distribution of clinical adaptation cadence decisions.
- **Figure 5.** Radiobiological drivers and clinical guardrails: (A) joint 10-parameter tumour-plus-OAR global Sobol sensitivity ($S_{Ti}$) heatmap; (B) high-dose LQL vs. LQ maximum $|\Delta \text{NTCP}|$ across LKB OARs (logistic endpoints invariant); (C) external validation on 167 unseen 3-OAR OpenKBP HNSCC plans; (D) sensitivity of adaptive composite toxicity to inter-organ event correlation ($\rho_{\text{event}} \in \{0.0, 0.25, 0.50\}$).
